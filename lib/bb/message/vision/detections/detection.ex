# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Message.Vision.Detections.Detection do
  @moduledoc """
  One object found in a frame.

  - `class` - the model's class index
  - `label` - the model's label for that class, or `nil` if the model
    declares no label for it
  - `score` - confidence, from 0.0 to 1.0
  - `box` - `{x1, y1, x2, y2}` in frame pixels: the top-left and bottom-right
    corners, with the origin at the top-left corner of the top-left pixel
  """

  defstruct [:class, :label, :score, :box]

  @type box :: {float(), float(), float(), float()}

  @type t :: %__MODULE__{
          class: non_neg_integer(),
          label: String.t() | nil,
          score: float(),
          box: box()
        }

  @doc false
  @spec valid?(term()) :: boolean()
  def valid?(%__MODULE__{class: class, label: label, score: score, box: box}),
    do: class?(class) and label?(label) and score?(score) and box?(box)

  def valid?(_other), do: false

  defp class?(class), do: is_integer(class) and class >= 0
  defp label?(label), do: is_nil(label) or is_binary(label)
  defp score?(score), do: is_float(score) and score >= 0.0 and score <= 1.0

  defp box?({x1, y1, x2, y2})
       when is_float(x1) and is_float(y1) and is_float(x2) and is_float(y2),
       do: x1 <= x2 and y1 <= y2

  defp box?(_box), do: false
end
