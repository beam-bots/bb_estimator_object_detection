# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

if Code.ensure_loaded?(Igniter) do
  defmodule Mix.Tasks.BbEstimatorObjectDetection.Install do
    @shortdoc "Installs BB.Estimator.ObjectDetection into a project"
    @moduledoc """
    #{@shortdoc}

    Installs `bb_inference`, which the estimator needs its model declared
    through. The estimator nests inside a camera sensor and names a model,
    and the installer can't tell which camera or which model you want, so it
    prints a snippet to paste rather than editing the robot.

    ## Example

    ```bash
    mix igniter.install bb_estimator_object_detection
    ```
    """

    use Igniter.Mix.Task

    @impl Igniter.Mix.Task
    def info(_argv, _parent) do
      %Igniter.Mix.Task.Info{
        composes: ["bb_inference.install"],
        schema: [robot: :string],
        aliases: [r: :robot]
      }
    end

    @impl Igniter.Mix.Task
    def igniter(igniter) do
      igniter
      |> Igniter.compose_task("bb_inference.install", igniter.args.argv)
      |> Igniter.add_notice(notice())
    end

    defp notice do
      """
      bb_estimator_object_detection: declare a model with an object-detection
      codec, and nest the estimator inside a camera sensor:

          inference do
            model :detector do
              runtime BB.Inference.TFLite
              source "https://storage.googleapis.com/download.tensorflow.org/models/tflite/coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip"
              archive_member "detect.tflite"
              sha256 "e4b118e5e4531945de2e659742c7c590f7536f8d0ed26d135abcfe83b4779d13"
              codec {BB.Estimator.ObjectDetection.FinalDetections, mean: 127.5, std: 127.5}
              labels BB.Estimator.ObjectDetection.Labels.coco90()
            end
          end

          sensor :camera, {BB.Camera.V4L, device: "/dev/video0"} do
            estimator :objects, {BB.Estimator.ObjectDetection, model: :detector}
          end

      The model also needs its runtime's package (bb_inference_tflite above).
      Subscribers to [:sensor, <link>, :camera, :objects] receive a
      BB.Message.Vision.Detections for every frame the estimator examines.
      """
    end
  end
else
  defmodule Mix.Tasks.BbEstimatorObjectDetection.Install do
    @shortdoc "Installs BB.Estimator.ObjectDetection into a project"
    @moduledoc false
    use Mix.Task

    def run(_argv) do
      Mix.shell().error("""
      The bb_estimator_object_detection.install task requires igniter.

          mix igniter.install bb_estimator_object_detection
      """)

      exit({:shutdown, 1})
    end
  end
end
