# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Estimator.ObjectDetection.Codec do
  @moduledoc """
  The `:object_detection` task: what a `BB.Inference.ModelCodec` for an
  object detector takes and gives, and the one thing it must say beyond the
  generic contract.

  A detection codec implements both behaviours:

      @behaviour BB.Inference.ModelCodec
      @behaviour BB.Estimator.ObjectDetection.Codec

      @impl BB.Inference.ModelCodec
      def task, do: :object_detection

  ## Encode

  `c:BB.Inference.ModelCodec.encode/2` receives a
  `BB.Estimator.ObjectDetection.Codec.Input`: a `{:raw, :I420}` frame and the
  minimum score. It prepares the frame with `BB.Inference.Image.prepare/2`,
  which hands the work to the model's runtime, and carries the returned
  transform, and the threshold, in its context.

  ## Decode

  `c:BB.Inference.ModelCodec.decode/3` returns every candidate scoring at
  least the threshold, as `BB.Message.Vision.Detections.Detection` structs
  with boxes in frame pixels (`BB.Inference.Image.to_frame/2`)
  and `label: nil`. The estimator adds labels from the model.

  Most of a detector's output is below the threshold, so a codec reading a
  quantised output dequantises only the values it reads, with
  `BB.Inference.Quantisation.value/5`, rather than the whole tensor.

  ## Non-maximum suppression

  `c:nms?/1` says whether the candidates still overlap and need
  non-maximum suppression, which the estimator then applies. A model that
  ends in its own NMS says `false`.
  """

  defmodule Input do
    @moduledoc "What an object-detection codec encodes."

    defstruct [:frame, :score_threshold]

    @type t :: %__MODULE__{
            frame: BB.Message.Camera.Frame.t(),
            score_threshold: float()
          }
  end

  @doc "Whether the decoded candidates still need non-maximum suppression."
  @callback nms?(state :: term()) :: boolean()
end
