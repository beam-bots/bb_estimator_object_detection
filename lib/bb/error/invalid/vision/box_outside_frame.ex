# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Error.Invalid.Vision.BoxOutsideFrame do
  @moduledoc """
  A detection's box extends beyond the frame it was found in.

  Raised by `c:BB.Message.validate/1` on a `BB.Message.Vision.Detections`.
  The estimator clips every box to the frame, so this means a detections
  message built some other way.
  """
  use BB.Error,
    class: :invalid,
    fields: [:box, :width, :height]

  @type t :: %__MODULE__{
          box: {float(), float(), float(), float()},
          width: pos_integer(),
          height: pos_integer()
        }

  defimpl BB.Error.Severity do
    def severity(_), do: :error
  end

  def message(error) do
    "Box #{inspect(error.box)} extends beyond a #{error.width}x#{error.height} frame."
  end
end
