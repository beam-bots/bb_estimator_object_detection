# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Estimator.ObjectDetection.Test.NeedsNms do
  @moduledoc "`FinalDetections`, but saying its candidates still need suppression."

  @behaviour BB.Inference.ModelCodec
  @behaviour BB.Estimator.ObjectDetection.Codec

  alias BB.Estimator.ObjectDetection.FinalDetections

  @impl BB.Inference.ModelCodec
  defdelegate task, to: FinalDetections
  @impl BB.Inference.ModelCodec
  defdelegate options_schema, to: FinalDetections
  @impl BB.Inference.ModelCodec
  defdelegate fit(description, opts), to: FinalDetections
  @impl BB.Inference.ModelCodec
  defdelegate encode(input, state), to: FinalDetections
  @impl BB.Inference.ModelCodec
  defdelegate decode(outputs, context, state), to: FinalDetections

  @impl BB.Estimator.ObjectDetection.Codec
  def nms?(_state), do: true
end
