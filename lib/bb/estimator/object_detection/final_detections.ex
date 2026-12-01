# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Estimator.ObjectDetection.FinalDetections do
  @moduledoc """
  A codec for detection models that finish with their own decode and
  non-maximum suppression, whatever brand they are.

  Two output layouts are recognised:

  - **TFLite's `TFLite_Detection_PostProcess`**: four outputs, in this order -
    boxes `{1, N, 4}` as normalised `{ymin, xmin, ymax, xmax}`, classes
    `{1, N}`, scores `{1, N}` and a count `{1}`. Classes and scores have the
    same shape and type, so they are told apart only by their order.
  - **Rows**: one output of `{N, 6}` or `{1, N, 6}`, each row
    `{x1, y1, x2, y2, score, class}` in model-input pixels.

  Either may be quantised; values are dequantised as they are read.

  The input conventions differ from model to model and default to RGB,
  stretched to fill, with no normalisation. TensorFlow's SSD MobileNet was
  trained on pixels scaled to -1..1, so it takes `mean: 127.5, std: 127.5`,
  quantised or not: the quantised version's `u8` input has a scale of 1/128
  and a zero point of 128, which maps those values back onto raw pixels.

  ## Options

  #{Spark.Options.docs(BB.Estimator.ObjectDetection.Image.options_schema())}
  """

  @behaviour BB.Inference.ModelCodec
  @behaviour BB.Estimator.ObjectDetection.Codec

  alias BB.Estimator.ObjectDetection.Codec.Input
  alias BB.Estimator.ObjectDetection.Image
  alias BB.Inference.Description
  alias BB.Inference.Description.Tensor
  alias BB.Inference.Quantisation
  alias BB.Message.Vision.Detections.Detection

  @impl BB.Inference.ModelCodec
  def task, do: :object_detection

  @impl BB.Inference.ModelCodec
  def options_schema, do: Spark.Options.new!(Image.options_schema())

  @impl BB.Inference.ModelCodec
  def fit(%Description{inputs: [input], outputs: outputs}, opts) do
    with {:ok, spec} <- Image.spec(input, opts),
         {:ok, layout} <- output_layout(outputs) do
      {:ok, %{spec: spec, layout: layout}}
    else
      {:error, image} when is_binary(image) -> {:error, "#{image}, and #{expected_outputs()}"}
      :error -> {:error, expected()}
    end
  end

  def fit(_description, _opts), do: {:error, expected()}

  @impl BB.Inference.ModelCodec
  def encode(%Input{frame: frame, score_threshold: threshold}, state) do
    with {:ok, tensor, transform} <- Image.prepare(frame, state.spec) do
      {:ok, %{state.spec.name => tensor}, {transform, threshold}}
    end
  end

  @impl BB.Inference.ModelCodec
  def decode(outputs, {transform, threshold}, state) do
    {:ok, decode_layout(state.layout, outputs, threshold, state.spec, transform)}
  end

  @impl BB.Estimator.ObjectDetection.Codec
  def nms?(_state), do: false

  defp decode_layout(
         {:postprocess, boxes, classes, scores, count},
         outputs,
         threshold,
         spec,
         transform
       ) do
    found = outputs |> read_all(count) |> hd() |> trunc() |> min(elem(scores.shape, 1))
    box_values = read_all(outputs, boxes) |> List.to_tuple()
    class_values = read_all(outputs, classes) |> List.to_tuple()
    score_values = read_all(outputs, scores) |> List.to_tuple()

    for index <- 0..(found - 1)//1,
        score = elem(score_values, index),
        score >= threshold do
      ymin = elem(box_values, index * 4)
      xmin = elem(box_values, index * 4 + 1)
      ymax = elem(box_values, index * 4 + 2)
      xmax = elem(box_values, index * 4 + 3)
      box = {xmin * spec.width, ymin * spec.height, xmax * spec.width, ymax * spec.height}
      detection(trunc(elem(class_values, index)), score, box, transform)
    end
  end

  defp decode_layout({:rows, output}, outputs, threshold, _spec, transform) do
    tensor = Map.fetch!(outputs, output.name)
    binary = Nx.to_binary(tensor)
    type = Nx.type(tensor)
    value = &Quantisation.value(binary, &1, type, output.quantisation, output.shape)

    for row <- 0..(div(Nx.size(tensor), 6) - 1)//1,
        score = value.(row * 6 + 4),
        score >= threshold do
      box = {value.(row * 6), value.(row * 6 + 1), value.(row * 6 + 2), value.(row * 6 + 3)}
      detection(trunc(value.(row * 6 + 5)), score, box, transform)
    end
  end

  defp detection(class, score, box, transform) do
    %Detection{
      class: class,
      score: score |> min(1.0) |> max(0.0) |> Kernel.*(1.0),
      box: Image.to_frame(box, transform)
    }
  end

  defp read_all(outputs, %Tensor{name: name, quantisation: quantisation, shape: shape}) do
    tensor = Map.fetch!(outputs, name)
    binary = Nx.to_binary(tensor)
    type = Nx.type(tensor)

    for index <- 0..(Nx.size(tensor) - 1)//1,
        do: Quantisation.value(binary, index, type, quantisation, shape)
  end

  defp output_layout([
         %Tensor{shape: {1, n, 4}} = boxes,
         %Tensor{shape: {1, n}} = classes,
         %Tensor{shape: {1, n}} = scores,
         %Tensor{shape: {1}} = count
       ])
       when is_integer(n),
       do: {:ok, {:postprocess, boxes, classes, scores, count}}

  defp output_layout([%Tensor{shape: {_n, 6}} = output]), do: {:ok, {:rows, output}}
  defp output_layout([%Tensor{shape: {1, _n, 6}} = output]), do: {:ok, {:rows, output}}
  defp output_layout(_outputs), do: :error

  defp expected, do: "one image input, and #{expected_outputs()}"

  defp expected_outputs do
    "either four outputs ({1, N, 4} boxes, {1, N} classes, {1, N} scores, {1} count) " <>
      "or one {N, 6} or {1, N, 6} output"
  end
end
