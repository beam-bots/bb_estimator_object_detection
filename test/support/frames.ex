# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Estimator.ObjectDetection.Test.Frames do
  @moduledoc "I420 frames for feeding through `BB.Camera.Synthetic`."

  @doc """
  A `width` x `height` I420 frame filled with one BGR colour, converted by
  OpenCV the way a camera driver's frames would have been.
  """
  @spec solid(pos_integer(), pos_integer(), {0..255, 0..255, 0..255}) :: binary()
  def solid(width, height, {b, g, r}) do
    pixels = :binary.copy(<<b, g, r>>, width * height)

    pixels
    |> Evision.Mat.from_binary({:u, 8}, height, width, 3)
    |> Evision.cvtColor(Evision.Constant.cv_COLOR_BGR2YUV_I420())
    |> Evision.Mat.to_binary()
  end
end
