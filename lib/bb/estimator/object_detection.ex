# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Estimator.ObjectDetection do
  @moduledoc """
  Finds objects in camera frames with any object-detection model declared in
  the robot's `inference` section.

      inference do
        model :detector do
          runtime BB.Inference.OpenCV
          source "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx"
          sha256 "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d"
          codec BB.Estimator.Yolo.YoloX
          labels BB.Estimator.ObjectDetection.Labels.coco80()
        end
      end

      topology do
        link :head do
          sensor :camera, {BB.Camera.V4L, device: "/dev/video0"} do
            estimator :objects, {BB.Estimator.ObjectDetection, model: :detector}
          end
        end
      end

  It names only the model. Everything about the artefact - how to prepare a
  frame for it, how to read what it gives back - belongs to the model's
  codec, so swapping one artefact for another changes the `model` and
  nothing here. Compiling the robot fails if `:model` names no model, or one
  whose codec isn't an object detector.

  ## What it does with each frame

  1. The codec prepares the frame and decodes the model's output into
     candidates at or above `:score_threshold`
     (`BB.Inference.infer/4`).
  2. If the codec says its candidates still overlap, it suppresses those
     overlapping by more than `:nms_threshold` intersection-over-union,
     keeping the highest scoring, whatever their class (`suppress/3`).
  3. It labels each detection from the model's `labels`, sorts them highest
     score first, and publishes a `BB.Message.Vision.Detections` at its own
     path, with the frame's `frame_id` and capture time.

  It publishes for every frame it examines, including frames with nothing in
  them. Only `{:raw, :I420}` frames are read; anything else is ignored. Like
  every camera estimator, it is handed the newest frame each time it finishes
  the last, so a model slower than the camera skips frames rather than falling
  behind.

  ## Limiting the rate

  Left alone, it examines frames as fast as the model allows, which on a small
  board means as fast as the CPU allows. Two cameras each feeding a detector
  and another model will saturate a Raspberry Pi. `:max_rate` caps it:

      estimator :objects,
                {BB.Estimator.ObjectDetection, model: :detector, max_rate: ~u(5 hertz)}

  The cap is applied before a frame is asked for, not after it arrives, so
  each frame examined is still the newest the camera has. Like any option, it
  can be set from a parameter and changed while the robot runs. Set
  `:overlay_lifetime` longer than the interval, or the boxes expire between
  results.

  ## Overlay lifetime

  Each `BB.Message.Vision.Detections` is drawn over the camera's video, and
  stays up for `:overlay_lifetime` after the frame was captured unless a
  newer result replaces it first. The default of 500 milliseconds suits a
  detector that answers several times a second. A slower one - CPU inference
  on a small board, or one model shared between cameras - flickers, its boxes
  expiring before the next result arrives; set the lifetime a little above
  the expected interval between results, remembering that the time spent
  waiting for and running the model counts against it.

  `:infinity` keeps the boxes up until the next result, empty or not,
  replaces them. The cost is that an estimator that stalls leaves its last
  boxes on screen. One that stops - shut down, crashed or giving up on its
  model - publishes an empty result as it goes, clearing them, though one
  killed outright (`:kill`, or the whole VM going down) can't.

  ## Start-up

  It fetches the loaded model in `handle_continue/2`, waiting for the model to
  finish loading. If the model isn't running - in simulation, models are
  omitted unless declared with `simulation :start` - it logs why and stops,
  and its supervisor restarts it like any component that can't start.

  ## Telemetry

  Each frame is a `[:bb, :estimator, :object_detection]` span, with
  `%{robot: robot, path: path, model: model}` metadata and the number of
  detections in the stop metadata. Inside it, `BB.Inference.infer/4` emits
  its own spans for encoding, running and decoding.
  """

  import BB.Unit
  import BB.Unit.Option

  use BB.Estimator,
    options_schema: [
      model: [
        type: BB.Inference.model_ref(:object_detection),
        required: true,
        doc: "The name of an object-detection model declared in the robot's `inference` section."
      ],
      score_threshold: [
        type: :float,
        default: 0.3,
        doc: "The minimum score a detection must have to be published."
      ],
      nms_threshold: [
        type: :float,
        default: 0.45,
        doc: """
        The intersection-over-union above which the lower scoring of two
        overlapping detections is dropped, whatever their classes. Only used when
        the model's codec says its output still needs suppression.
        """
      ],
      overlay_lifetime: [
        type: {:or, [unit_type(compatible: :second, min: ~u(0 second)), {:in, [:infinity]}]},
        default: ~u(500 millisecond),
        doc: """
        How long each result's boxes stay over the camera's video without a
        newer result, counted from capture, or `:infinity` to keep them until
        replaced. See "Overlay lifetime".
        """
      ],
      max_rate: [
        type: unit_type(compatible: :hertz),
        doc: """
        The most frames a second to examine, or unset to examine one each time
        the last is done. See "Limiting the rate".
        """
      ]
    ]

  require Logger

  alias BB.Estimator.ObjectDetection.Codec.Input
  alias BB.Inference.LoadedModel
  alias BB.Message
  alias BB.Message.Camera.Frame
  alias BB.Message.Vision.Detections
  alias BB.Message.Vision.Detections.Detection

  @impl BB.Estimator
  def init(opts) do
    %{robot: robot, path: path} = Keyword.fetch!(opts, :bb)

    # Trapping exits makes `terminate/2` run when the supervisor stops us, so
    # the last boxes can be cleared rather than left over the video.
    Process.flag(:trap_exit, true)

    {:ok,
     %{
       robot: robot,
       path: path,
       model: Keyword.fetch!(opts, :model),
       score_threshold: Keyword.fetch!(opts, :score_threshold),
       nms_threshold: Keyword.fetch!(opts, :nms_threshold),
       overlay_lifetime: Keyword.fetch!(opts, :overlay_lifetime),
       loaded: nil,
       labels: {},
       last_frame: nil
     }, {:continue, :load}}
  end

  @impl BB.Estimator
  def handle_continue(:load, state) do
    case BB.Inference.loaded_model(state.robot, state.model) do
      {:ok, loaded} ->
        {:noreply, %{state | loaded: loaded, labels: List.to_tuple(loaded.labels)}}

      {:error, error} ->
        stop(state, "can't start", error)
    end
  end

  @impl BB.Estimator
  def handle_options(new_opts, state) do
    {:ok,
     %{
       state
       | score_threshold: Keyword.fetch!(new_opts, :score_threshold),
         nms_threshold: Keyword.fetch!(new_opts, :nms_threshold),
         overlay_lifetime: Keyword.fetch!(new_opts, :overlay_lifetime)
     }}
  end

  @impl BB.Estimator
  def handle_input(%Message{payload: %Frame{format: {:raw, :I420}} = frame} = message, state) do
    metadata = %{robot: state.robot, path: state.path, model: state.model}

    result =
      BB.Telemetry.span([:bb, :estimator, :object_detection], metadata, fn ->
        result = detect(frame, state)
        {result, Map.put(metadata, :detections, detections_count(result))}
      end)

    case result do
      {:ok, detections} ->
        {:reply, [out: publish(message, frame, detections, state)],
         %{state | last_frame: {message.frame_id, frame.width, frame.height}}}

      {:error, error} ->
        stop(state, "failed", error)
    end
  end

  def handle_input(_other, state), do: {:noreply, state}

  @impl BB.Estimator
  def max_rate(opts), do: opts[:max_rate]

  @impl BB.Estimator
  def terminate(_reason, %{last_frame: nil}), do: :ok

  def terminate(_reason, %{last_frame: {frame_id, width, height}} = state) do
    message =
      Message.new!(Detections, frame_id,
        detections: [],
        width: width,
        height: height,
        overlay_lifetime: state.overlay_lifetime
      )

    {:reply, [out: message]}
  end

  @doc """
  Non-maximum suppression: of any two detections whose boxes overlap by more
  than `nms_threshold` intersection-over-union, drop the lower scoring,
  whatever their classes. Detections below `score_threshold` are dropped too.

  Suppression ignores class, as YOLOX's own post-processing does: a detector
  often scores one object as two similar classes - a dog and a cat - from
  neighbouring cells, and only the more confident should survive.
  """
  @spec suppress([Detection.t()], float(), float()) :: [Detection.t()]
  def suppress([], _score_threshold, _nms_threshold), do: []

  def suppress(detections, score_threshold, nms_threshold) do
    boxes = Enum.map(detections, fn %{box: {x1, y1, x2, y2}} -> {x1, y1, x2 - x1, y2 - y1} end)
    scores = Enum.map(detections, & &1.score)
    indexed = List.to_tuple(detections)

    boxes
    |> Evision.DNN.nmsBoxes(scores, score_threshold, nms_threshold)
    |> Enum.map(&elem(indexed, &1))
  end

  defp detect(frame, %{loaded: %LoadedModel{} = loaded} = state) do
    input = %Input{frame: frame, score_threshold: state.score_threshold}

    with {:ok, candidates} <- BB.Inference.infer(state.robot, loaded, input) do
      candidates
      |> suppress_if_needed(loaded, state)
      |> Enum.map(&label(&1, state.labels))
      |> Enum.sort_by(& &1.score, :desc)
      |> then(&{:ok, &1})
    end
  end

  defp suppress_if_needed(candidates, loaded, state) do
    if loaded.codec.nms?(loaded.codec_state),
      do: suppress(candidates, state.score_threshold, state.nms_threshold),
      else: candidates
  end

  defp label(%{class: class} = detection, labels) when class < tuple_size(labels),
    do: %{detection | label: elem(labels, class)}

  defp label(detection, _labels), do: detection

  defp publish(message, frame, detections, state) do
    Message.new!(
      Detections,
      message.frame_id,
      [
        detections: detections,
        width: frame.width,
        height: frame.height,
        overlay_lifetime: state.overlay_lifetime
      ],
      monotonic_time: message.monotonic_time,
      wall_time: message.wall_time
    )
  end

  defp detections_count({:ok, detections}), do: length(detections)
  defp detections_count(_error), do: 0

  # Stops with a `{:shutdown, _}` reason, so the supervisor restarts it as it
  # would after a crash, without a crash report carrying the model's codec
  # state.
  defp stop(state, what, error) do
    Logger.error(
      "#{inspect(state.robot)} object detection #{inspect(state.path)} #{what}: " <>
        describe_error(error)
    )

    {:stop, {:shutdown, error}, %{state | loaded: nil}}
  end

  defp describe_error(error) when is_exception(error), do: Exception.message(error)
  defp describe_error(error), do: inspect(error)
end
