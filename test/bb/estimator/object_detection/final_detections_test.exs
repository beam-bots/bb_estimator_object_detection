# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Estimator.ObjectDetection.FinalDetectionsTest do
  use ExUnit.Case, async: true

  alias BB.Estimator.ObjectDetection.Codec.Input
  alias BB.Estimator.ObjectDetection.FinalDetections
  alias BB.Estimator.ObjectDetection.Test.Frames
  alias BB.Inference.Description
  alias BB.Inference.Description.Tensor
  alias BB.Inference.Quantisation
  alias BB.Inference.Test.ScriptedRuntime
  alias BB.Message.Camera.Frame
  alias BB.Message.Vision.Detections.Detection

  @input %Tensor{name: "image", shape: {1, 10, 10, 3}, type: {:u, 8}}

  @postprocess [
    %Tensor{name: "boxes", shape: {1, 3, 4}, type: {:f, 32}},
    %Tensor{name: "classes", shape: {1, 3}, type: {:f, 32}},
    %Tensor{name: "scores", shape: {1, 3}, type: {:f, 32}},
    %Tensor{name: "count", shape: {1}, type: {:f, 32}}
  ]

  test "performs object detection, needing no suppression" do
    assert FinalDetections.task() == :object_detection
    {:ok, state} = fit(%Description{inputs: [@input], outputs: @postprocess})
    refute FinalDetections.nms?(state)
  end

  describe "the post-processed layout" do
    test "reads normalised boxes, classes and scores, up to the count" do
      {:ok, state} = fit(%Description{inputs: [@input], outputs: @postprocess})

      outputs = %{
        "boxes" =>
          Nx.tensor([[[0.1, 0.2, 0.5, 0.6], [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.1, 0.1]]]),
        "classes" => Nx.tensor([[3.0, 7.0, 1.0]]),
        "scores" => Nx.tensor([[0.8, 0.2, 0.9]]),
        "count" => Nx.tensor([2.0])
      }

      # A 20x20 frame stretched to 10x10: frame pixels are twice model pixels,
      # and normalised coordinates are fractions of the frame.
      assert [%Detection{class: 3, label: nil, score: score, box: box}] =
               detect(state, outputs, frame(20, 20), 0.5)

      assert_in_delta score, 0.8, 1.0e-6
      assert_boxes_near(box, {4.0, 2.0, 12.0, 10.0})
    end
  end

  describe "the rows layout" do
    test "reads quantised rows, dequantising them" do
      rows = %Tensor{
        name: "rows",
        shape: {2, 6},
        type: {:u, 8},
        quantisation: %Quantisation{scale: 0.5, zero_point: 0}
      }

      {:ok, state} = fit(%Description{inputs: [@input], outputs: [rows]})

      # At scale 0.5, raw 2 is 1.0, raw 8 is 4.0, raw 4 is class 2 and raw 1 is
      # a score of 0.5, below the threshold.
      outputs = %{"rows" => Nx.tensor([[2, 2, 8, 8, 2, 4], [0, 0, 4, 4, 1, 2]], type: :u8)}

      assert [%Detection{class: 2, score: 1.0, box: {1.0, 1.0, 4.0, 4.0}}] =
               detect(state, outputs, frame(10, 10), 0.6)
    end
  end

  test "says what it expected and doesn't fit another layout" do
    outputs = [%Tensor{name: "output", shape: {1, 3549, 85}, type: {:f, 32}}]

    assert {:error, message} = fit(%Description{inputs: [@input], outputs: outputs})
    assert message =~ "four outputs ({1, N, 4} boxes, {1, N} classes, {1, N} scores, {1} count)"
    assert message =~ "{N, 6} or {1, N, 6}"
  end

  test "says what it expected of an input it can't prepare" do
    input = %Tensor{name: "tokens", shape: {1, 128}, type: {:s, 64}}

    assert {:error, message} = fit(%Description{inputs: [input], outputs: @postprocess})
    assert message =~ "an image input"
  end

  defp fit(description) do
    {:ok, opts} = Spark.Options.validate([], FinalDetections.options_schema())
    FinalDetections.fit(%{description | runtime: ScriptedRuntime}, opts)
  end

  defp detect(state, outputs, frame, threshold) do
    {:ok, %{"image" => _image}, context} =
      FinalDetections.encode(%Input{frame: frame, score_threshold: threshold}, state)

    {:ok, detections} = FinalDetections.decode(outputs, context, state)
    detections
  end

  defp frame(width, height) do
    %Frame{
      format: {:raw, :I420},
      width: width,
      height: height,
      data: Frames.solid(width, height, {0, 0, 0})
    }
  end

  defp assert_boxes_near(actual, expected) do
    for {a, e} <- Enum.zip(Tuple.to_list(actual), Tuple.to_list(expected)),
        do: assert_in_delta(a, e, 1.0e-4)
  end
end
