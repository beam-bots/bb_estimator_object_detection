# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Message.Vision.DetectionsTest do
  use ExUnit.Case, async: true

  import BB.Unit

  alias BB.Camera.Annotation
  alias BB.Camera.Annotation.{Layer, Points, Text}
  alias BB.Error.Invalid.Vision.BoxOutsideFrame
  alias BB.Message.Vision.Detections
  alias BB.Message.Vision.Detections.Detection

  @dog %Detection{class: 16, label: "dog", score: 0.85, box: {10.0, 20.0, 110.0, 220.0}}

  test "a valid message is built" do
    assert {:ok, %BB.Message{payload: %Detections{detections: [@dog]}}} =
             Detections.new(:camera, detections: [@dog], width: 640, height: 480)
  end

  test "an empty list is valid" do
    assert {:ok, _message} = Detections.new(:camera, detections: [], width: 640, height: 480)
  end

  test "a malformed detection is refused, naming which" do
    bad = %{@dog | score: 1.5}

    assert {:error, error} =
             Detections.new(:camera, detections: [@dog, bad], width: 640, height: 480)

    assert Exception.message(error) =~ "expected element 1 to be a detection"
  end

  test "a box outside the frame is refused" do
    assert {:error, %BoxOutsideFrame{box: {10.0, 20.0, 110.0, 220.0}}} =
             Detections.new(:camera, detections: [@dog], width: 100, height: 480)
  end

  test "draws each detection's box and label as an annotation" do
    {:ok, message} = Detections.new(:camera, detections: [@dog], width: 640, height: 480)

    assert %Layer{width: 640, height: 480, primitives: [%Points{} = box, %Text{} = label]} =
             Annotation.layer(message.payload)

    assert box.points == [{10.0, 20.0}, {110.0, 20.0}, {110.0, 220.0}, {10.0, 220.0}]
    assert label.text == "dog 85%"
    assert label.position == {10.0, 20.0}
  end

  test "labels an unlabelled detection with its class" do
    detection = %{@dog | label: nil}
    {:ok, message} = Detections.new(:camera, detections: [detection], width: 640, height: 480)

    assert %Layer{primitives: [_box, %Text{text: "16 85%"}]} = Annotation.layer(message.payload)
  end

  test "the annotation lives 500 milliseconds by default" do
    {:ok, message} = Detections.new(:camera, detections: [@dog], width: 640, height: 480)

    assert %Layer{lifetime: lifetime} = Annotation.layer(message.payload)
    assert lifetime == ~u(500 millisecond)
  end

  test "the annotation lives for the message's overlay lifetime" do
    {:ok, message} =
      Detections.new(:camera,
        detections: [@dog],
        width: 640,
        height: 480,
        overlay_lifetime: :infinity
      )

    assert %Layer{lifetime: :infinity} = Annotation.layer(message.payload)
  end
end
