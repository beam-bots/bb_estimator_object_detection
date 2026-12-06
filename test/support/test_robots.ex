# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Estimator.ObjectDetection.Test.Rows do
  @moduledoc """
  Model descriptions for the test robots: a `{1, 32, 32, 3}` `u8` image input
  and a `{1, N, 6}` rows output, `{x1, y1, x2, y2, score, class}` in input
  pixels.
  """

  alias BB.Inference.Description.Tensor

  def input, do: %Tensor{name: "image", shape: {1, 32, 32, 3}, type: {:u, 8}}

  def output(rows) do
    {%Tensor{name: "rows", shape: {1, length(rows), 6}, type: {:f, 32}}, List.flatten(rows)}
  end
end

defmodule BB.Estimator.ObjectDetection.Test.Robot do
  @moduledoc """
  A 64x48 camera and a model whose input is 32x32, stretched, so a model
  pixel is two frame pixels across and one and a half down.
  """
  use BB, extensions: [BB.Inference]

  alias BB.Estimator.ObjectDetection.Test.{Frames, Rows}

  inference do
    model :detector do
      runtime {BB.Estimator.ObjectDetection.Test.ScriptedRuntime,
               input: Rows.input(),
               outputs: [
                 Rows.output([
                   [4.0, 4.0, 12.0, 12.0, 0.9, 1.0],
                   [16.0, 16.0, 24.0, 24.0, 0.2, 0.0],
                   [0.0, 0.0, 40.0, 40.0, 0.5, 5.0]
                 ])
               ]}

      source "test/fixtures/model.bin"
      codec BB.Estimator.ObjectDetection.FinalDetections
      labels ["cat", "dog"]
    end
  end

  topology do
    link :base do
      sensor :camera,
             {BB.Camera.Synthetic,
              clock: :external, width: 64, height: 48, frames: [Frames.solid(64, 48, {0, 0, 255})]} do
        estimator :objects, {BB.Estimator.ObjectDetection, model: :detector}
      end
    end
  end
end

defmodule BB.Estimator.ObjectDetection.Test.NmsRobot do
  @moduledoc "Overlapping candidates from a codec that says they need suppressing."
  use BB, extensions: [BB.Inference]

  alias BB.Estimator.ObjectDetection.Test.{Frames, Rows}

  inference do
    model :detector do
      runtime {BB.Estimator.ObjectDetection.Test.ScriptedRuntime,
               input: Rows.input(),
               outputs: [
                 Rows.output([
                   [4.0, 4.0, 20.0, 20.0, 0.8, 0.0],
                   [5.0, 5.0, 20.0, 20.0, 0.9, 0.0],
                   [5.0, 5.0, 20.0, 20.0, 0.7, 1.0],
                   [24.0, 24.0, 30.0, 30.0, 0.6, 0.0]
                 ])
               ]}

      source "test/fixtures/model.bin"
      codec BB.Estimator.ObjectDetection.Test.NeedsNms
      labels ["cat", "dog"]
    end
  end

  topology do
    link :base do
      sensor :camera,
             {BB.Camera.Synthetic,
              clock: :external, width: 64, height: 48, frames: [Frames.solid(64, 48, {0, 0, 0})]} do
        estimator :objects, {BB.Estimator.ObjectDetection, model: :detector}
      end
    end
  end
end

defmodule BB.Estimator.ObjectDetection.Test.QuietRobot do
  @moduledoc "A model that finds nothing above the threshold, overlaid until replaced."
  use BB, extensions: [BB.Inference]

  alias BB.Estimator.ObjectDetection.Test.{Frames, Rows}

  inference do
    model :detector do
      runtime {BB.Estimator.ObjectDetection.Test.ScriptedRuntime,
               input: Rows.input(), outputs: [Rows.output([[4.0, 4.0, 12.0, 12.0, 0.1, 1.0]])]}

      source "test/fixtures/model.bin"
      codec BB.Estimator.ObjectDetection.FinalDetections
    end
  end

  topology do
    link :base do
      sensor :camera,
             {BB.Camera.Synthetic,
              clock: :external, width: 64, height: 48, frames: [Frames.solid(64, 48, {0, 0, 0})]} do
        estimator :objects,
                  {BB.Estimator.ObjectDetection, model: :detector, overlay_lifetime: :infinity}
      end
    end
  end
end

defmodule BB.Estimator.ObjectDetection.Test.SlowRobot do
  @moduledoc "A detector capped at one frame every thousand seconds."
  use BB, extensions: [BB.Inference]

  import BB.Unit

  alias BB.Estimator.ObjectDetection.Test.{Frames, Rows}

  inference do
    model :detector do
      runtime {BB.Estimator.ObjectDetection.Test.ScriptedRuntime,
               input: Rows.input(), outputs: [Rows.output([[4.0, 4.0, 12.0, 12.0, 0.9, 0.0]])]}

      source "test/fixtures/model.bin"
      codec BB.Estimator.ObjectDetection.FinalDetections
    end
  end

  topology do
    link :base do
      sensor :camera,
             {BB.Camera.Synthetic,
              clock: :external, width: 64, height: 48, frames: [Frames.solid(64, 48, {0, 0, 0})]} do
        estimator :objects,
                  {BB.Estimator.ObjectDetection, model: :detector, max_rate: ~u(0.001 hertz)}
      end
    end
  end
end
