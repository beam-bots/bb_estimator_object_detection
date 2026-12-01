# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule Mix.Tasks.BbEstimatorObjectDetection.InstallTest do
  use ExUnit.Case
  import Igniter.Test

  @moduletag :igniter

  defp project_with_robot do
    test_project()
    |> Igniter.compose_task("bb.install")
    |> apply_igniter!()
  end

  test "installs bb_inference into the robot" do
    project_with_robot()
    |> Igniter.compose_task("bb_estimator_object_detection.install")
    |> assert_has_patch("lib/test/robot.ex", """
    + |  use BB, extensions: [BB.Inference]
    """)
  end

  test "explains how to wire the estimator in" do
    igniter =
      project_with_robot()
      |> Igniter.compose_task("bb_estimator_object_detection.install")

    assert Enum.any?(igniter.notices, &(&1 =~ "{BB.Estimator.ObjectDetection, model: :detector}"))
  end
end
