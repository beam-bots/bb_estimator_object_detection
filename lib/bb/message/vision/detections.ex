# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Message.Vision.Detections do
  @moduledoc """
  The objects found in one camera frame.

  A reading, like `BB.Message.Vision.Fiducials`: one message per frame
  examined, whether or not anything was found. An empty `detections` list
  says the detector looked and saw nothing.

  The envelope is the frame's: `frame_id` is the camera that captured it, and
  `monotonic_time` and `wall_time` are when it was captured rather than when
  detection finished.

  ## Fields

  - `detections` - one `BB.Message.Vision.Detections.Detection` per object,
    highest score first
  - `width`, `height` - the dimensions of the frame, in pixels
  - `overlay_lifetime` - how long the annotation layer stays up after capture
    without a newer one, or `:infinity` to stay until replaced; 500
    milliseconds unless the publisher says otherwise

  Every box lies within the frame: `0.0 <= x1 <= x2 <= width` and
  `0.0 <= y1 <= y2 <= height`. `c:BB.Message.validate/1` refuses a message
  whose boxes don't, with `BB.Error.Invalid.Vision.BoxOutsideFrame`.
  """

  alias BB.Error.Invalid.Vision.BoxOutsideFrame
  alias BB.Message.Vision.Detections.Detection

  import BB.Unit
  import BB.Unit.Option

  defstruct [:detections, :width, :height, :overlay_lifetime]

  use BB.Message,
    schema: [
      detections: [
        type: {:custom, __MODULE__, :validate_detections, []},
        required: true,
        doc: "The objects found, as `BB.Message.Vision.Detections.Detection` structs"
      ],
      width: [type: :pos_integer, required: true, doc: "Frame width in pixels"],
      height: [type: :pos_integer, required: true, doc: "Frame height in pixels"],
      overlay_lifetime: [
        type: {:or, [unit_type(compatible: :second, min: ~u(0 second)), {:in, [:infinity]}]},
        default: ~u(500 millisecond),
        doc: "How long the annotation layer is shown after capture without a newer one"
      ]
    ]

  @type t :: %__MODULE__{
          detections: [Detection.t()],
          width: pos_integer(),
          height: pos_integer(),
          overlay_lifetime: Localize.Unit.t() | :infinity
        }

  @impl BB.Message
  def validate(%__MODULE__{} = detections) do
    case Enum.find(detections.detections, &(not inside?(&1.box, detections))) do
      nil ->
        :ok

      %Detection{box: box} ->
        {:error,
         BoxOutsideFrame.exception(box: box, width: detections.width, height: detections.height)}
    end
  end

  @doc false
  @spec validate_detections(term()) :: {:ok, [Detection.t()]} | {:error, String.t()}
  def validate_detections(detections) when is_list(detections) do
    case Enum.find_index(detections, &(not Detection.valid?(&1))) do
      nil ->
        {:ok, detections}

      index ->
        {:error,
         "expected element #{index} to be a detection with a non-negative integer class, " <>
           "a score from 0.0 to 1.0 and an {x1, y1, x2, y2} float box, got: " <>
           inspect(Enum.at(detections, index))}
    end
  end

  def validate_detections(other), do: {:error, "expected a list, got: #{inspect(other)}"}

  defp inside?({x1, y1, x2, y2}, %{width: width, height: height}),
    do: x1 >= 0.0 and y1 >= 0.0 and x2 <= width and y2 <= height

  defimpl BB.Camera.Annotation do
    @moduledoc """
    Draws each detection over the frame it was found in: its box, and its
    label and score at the box's top-left corner.

    The layer lives for the message's `overlay_lifetime` after capture. The
    estimator publishes once per frame it examines, including frames with
    nothing in them, so a newer result normally replaces this one; the
    default of 500 milliseconds rides out a slow frame or two without leaving
    a stalled detector's boxes over live video for long.
    """

    alias BB.Camera.Annotation.{Layer, Points, Text}

    @outline %{red: 1.0, green: 0.8, blue: 0.0, alpha: 1.0}
    @label %{red: 0.0, green: 0.0, blue: 0.0, alpha: 1.0}
    @label_background %{red: 1.0, green: 0.8, blue: 0.0, alpha: 0.8}

    def layer(detections) do
      Layer.new!(
        width: detections.width,
        height: detections.height,
        lifetime: detections.overlay_lifetime,
        primitives: Enum.flat_map(detections.detections, &draw/1)
      )
    end

    defp draw(%{box: {x1, y1, x2, y2}} = detection) do
      [
        Points.new!(
          type: :line_loop,
          points: [{x1, y1}, {x2, y1}, {x2, y2}, {x1, y2}],
          outline_color: @outline,
          thickness: 2.0
        ),
        Text.new!(
          position: {x1, y1},
          text: "#{detection.label || detection.class} #{round(detection.score * 100)}%",
          font_size: 14.0,
          text_color: @label,
          background_color: @label_background
        )
      ]
    end
  end
end
