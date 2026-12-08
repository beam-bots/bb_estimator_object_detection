# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Estimator.ObjectDetectionTest do
  use ExUnit.Case, async: false

  import BB.Unit

  alias BB.Camera
  alias BB.Camera.Synthetic

  alias BB.Estimator.ObjectDetection.Test.{NmsRobot, QuietRobot, Robot, SlowRobot}
  alias BB.Inference.Test.ScriptedRuntime

  alias BB.Message
  alias BB.Message.Camera.Frame
  alias BB.Message.Vision.Detections
  alias BB.Message.Vision.Detections.Detection

  @output_path [:sensor, :base, :camera, :objects]

  setup do
    :persistent_term.put({ScriptedRuntime, :recipient}, self())
    on_exit(fn -> :persistent_term.erase({ScriptedRuntime, :recipient}) end)
  end

  describe "each frame" do
    test "is prepared as the model's input" do
      start_robot(Robot)
      :ok = Synthetic.capture_frame(Robot, :camera)

      assert_receive {:scripted_runtime, :run, %{"image" => image}}
      assert Nx.shape(image) == {1, 32, 32, 3}
      assert Nx.type(image) == {:u, 8}

      # The frame is red, and the model takes RGB.
      [r, g, b] = image[[0, 0, 0]] |> Nx.to_flat_list()
      assert r > 200 and g < 50 and b < 50
    end

    test "publishes the detections above the threshold, labelled, in frame pixels" do
      start_robot(Robot)
      :ok = Synthetic.capture_frame(Robot, :camera)

      assert_receive {:bb, @output_path, %Message{payload: %Detections{} = detections}}
      assert %Detections{width: 64, height: 48} = detections

      assert [
               %Detection{class: 1, label: "dog", score: dog, box: {8.0, 6.0, 24.0, 18.0}},
               %Detection{class: 5, label: nil, score: unlabelled, box: {+0.0, +0.0, 64.0, 48.0}}
             ] = detections.detections

      assert_in_delta dog, 0.9, 1.0e-6
      assert_in_delta unlabelled, 0.5, 1.0e-6
    end

    test "publishes an empty list when nothing is found" do
      start_robot(QuietRobot)
      :ok = Synthetic.capture_frame(QuietRobot, :camera)

      assert_receive {:bb, @output_path, %Message{payload: %Detections{detections: []}}}
    end

    test "carries the overlay lifetime, 500 milliseconds by default" do
      start_robot(Robot)
      :ok = Synthetic.capture_frame(Robot, :camera)

      assert_receive {:bb, @output_path,
                      %Message{payload: %Detections{overlay_lifetime: lifetime}}}

      assert lifetime == ~u(500 millisecond)
    end

    test "carries an `:infinity` overlay lifetime" do
      start_robot(QuietRobot)
      :ok = Synthetic.capture_frame(QuietRobot, :camera)

      assert_receive {:bb, @output_path,
                      %Message{payload: %Detections{overlay_lifetime: :infinity}}}
    end

    test "suppresses overlapping detections, whatever their class, when the codec says to" do
      start_robot(NmsRobot)
      :ok = Synthetic.capture_frame(NmsRobot, :camera)

      assert_receive {:bb, @output_path, %Message{payload: %Detections{detections: detections}}}

      assert [{"cat", 0.9}, {"cat", 0.6}] =
               Enum.map(detections, &{&1.label, Float.round(&1.score, 1)})
    end

    test "carries the frame's capture time and frame_id" do
      start_robot(Robot)
      {:ok, subscription} = Camera.subscribe(Robot, :camera)
      ref = subscription.ref
      :ok = Camera.request(subscription)

      :ok = Synthetic.capture_frame(Robot, :camera)

      assert_receive {:bb_camera, ^ref, %Message{payload: %Frame{}} = frame}
      assert_receive {:bb, @output_path, %Message{payload: %Detections{}} = output}
      assert output.frame_id == frame.frame_id
      assert output.monotonic_time == frame.monotonic_time
    end

    test "is answered every time, not only the first" do
      start_robot(Robot)

      for _ <- 1..3 do
        :ok = Synthetic.capture_frame(Robot, :camera)
        assert_receive {:bb, @output_path, %Message{payload: %Detections{detections: [_, _]}}}
      end
    end

    test "emits a telemetry span with the number of detections" do
      test = self()
      handler = "object-detection-test-#{inspect(self())}"

      :telemetry.attach(
        handler,
        [:bb, :estimator, :object_detection, :stop],
        fn _event, measurements, metadata, _ -> send(test, {:span, measurements, metadata}) end,
        nil
      )

      on_exit(fn -> :telemetry.detach(handler) end)

      start_robot(Robot)
      :ok = Synthetic.capture_frame(Robot, :camera)

      assert_receive {:span, %{duration: _}, %{model: :detector, detections: 2, robot: Robot}}
    end
  end

  describe "with a max_rate" do
    test "holds back its request for the next frame until the next slot" do
      start_robot(SlowRobot)
      :ok = Synthetic.capture_frame(SlowRobot, :camera)
      assert_receive {:bb, @output_path, %Message{payload: %Detections{}}}

      assert %{deferred_request: {_, _, :parent}} =
               :sys.get_state(BB.Process.whereis(SlowRobot, :objects))
    end

    test "asks for the next frame at once without one" do
      start_robot(Robot)
      :ok = Synthetic.capture_frame(Robot, :camera)
      assert_receive {:bb, @output_path, %Message{payload: %Detections{}}}

      assert %{deferred_request: nil} = :sys.get_state(BB.Process.whereis(Robot, :objects))
    end
  end

  describe "stopping" do
    test "clears the overlay with an empty result" do
      # Subscribing links this process to the robot's PubSub registry, which
      # exits with `:shutdown` when the robot stops.
      Process.flag(:trap_exit, true)
      start_robot(Robot)
      :ok = Synthetic.capture_frame(Robot, :camera)
      assert_receive {:bb, @output_path, %Message{payload: %Detections{detections: [_, _]}}}

      stop_supervised!(Robot)

      assert_receive {:bb, @output_path,
                      %Message{payload: %Detections{detections: [], width: 64, height: 48}}}
    end
  end

  describe "in simulation" do
    test "the estimator can't start without its model, and says why" do
      log =
        ExUnit.CaptureLog.capture_log(fn ->
          start_supervised!({Robot, simulation: :kinematic})
          BB.subscribe(Robot, [:state_machine])
          assert_receive {:bb, [:state_machine], %Message{payload: %{to: :error}}}
        end)

      assert log =~ "object detection [:sensor, :base, :camera, :objects] can't start"
      assert log =~ "the robot is in :kinematic simulation, and models are omitted in simulation"
    end
  end

  defp start_robot(robot) do
    start_supervised!(robot)
    :sys.get_state(BB.Process.whereis(robot, :objects))
    {:ok, _} = BB.subscribe(robot, @output_path)
  end
end
