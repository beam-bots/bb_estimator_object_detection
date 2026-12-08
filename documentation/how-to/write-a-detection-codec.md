<!--
SPDX-FileCopyrightText: 2026 James Harton

SPDX-License-Identifier: Apache-2.0
-->

# Write a detection codec

A codec is what lets `BB.Estimator.ObjectDetection` use a model family it
doesn't know: it turns a camera frame into the model's input, and the model's
output into detections. This guide writes one for the `:object_detection`
task. It assumes you know your model's input and output layout, and have
[declared models](use-a-different-detection-model.md) before.

Check first that you need one. `BB.Estimator.ObjectDetection.FinalDetections`
reads any model ending in its own suppression, and `bb_estimator_yolo` reads
YOLOX.

The example uses a fictional detector with one image input and an output
shaped `{1, N, 6}`. Each row is `{centre_x, centre_y, width, height, score,
class}`, measured in input-image pixels, and the output still contains
overlapping boxes. `BB.Estimator.Yolo.YoloX`
is the full worked example of a real one; read it alongside this.

## Implement both behaviours

A detection codec is a `BB.Inference.ModelCodec` whose `task/0` is
`:object_detection`, and a `BB.Estimator.ObjectDetection.Codec`, which adds
one callback, `nms?/1`:

```elixir
defmodule MyRobot.CentreRows do
  @behaviour BB.Inference.ModelCodec
  @behaviour BB.Estimator.ObjectDetection.Codec

  alias BB.Estimator.ObjectDetection.Codec.Input
  alias BB.Inference.Description
  alias BB.Inference.Description.Tensor
  alias BB.Inference.Image
  alias BB.Inference.Quantisation
  alias BB.Message.Vision.Detections.Detection

  @impl BB.Inference.ModelCodec
  def task, do: :object_detection
end
```

The task is checked when the robot compiles: an estimator naming a model
whose codec's task isn't `:object_detection` fails to compile.

## Take the input conventions as options

Don't hard-code colour order, resizing or normalisation. They belong to the
artefact, and another conversion of the same network will differ. Merge
`Image.options_schema/1` into your options, with your artefact's conventions
as the defaults:

```elixir
@impl BB.Inference.ModelCodec
def options_schema do
  Spark.Options.new!(Image.options_schema(colour: :rgb, resize: :letterbox, pad: 114))
end
```

Users then override any of `colour`, `resize`, `letterbox_align`, `pad`,
`mean` and `std` on the model, and your codec never handles them itself. Add
options of your own to the same list if your decode needs any.

## Fit against the description

When the model loads, `fit/2` receives the runtime's
`BB.Inference.Description` - the model's inputs and outputs, in order, with
their names, shapes, types and quantisation - and the validated options.
Check the model is one you can read, build an `Image.Spec` for the image
input, and return whatever `encode/2` and `decode/3` will need:

```elixir
@impl BB.Inference.ModelCodec
def fit(
      %Description{inputs: [input], outputs: [%Tensor{shape: {1, _rows, 6}} = output]} =
        description,
      opts
    ) do
  with {:ok, spec} <- Image.spec(description, input, opts) do
    {:ok, %{spec: spec, output: output}}
  end
end

def fit(_description, _opts),
  do: {:error, "one image input, and one {1, N, 6} output of centre-format rows"}
```

On a mismatch, return a sentence saying what you expected. The model adds
what it found, and the whole line is what the user sees when they declare
your codec on the wrong artefact. `Image.spec/3` returns its own sentence
for an image input it can't prepare: it takes `{1, 3, H, W}` or
`{1, H, W, 3}`, of `u8`, `s8` or `f32`, with a fixed size, on a runtime that
can prepare images. Pass it the whole description: it records the runtime
from it, so `Image.prepare/2` knows whom to ask.

Do the work you can here rather than per frame. YOLOX's codec, for instance,
computes its anchor grid once in `fit/2`.

Match outputs by position or shape, not by name, unless your format fixes the
names. Different exports of one network name their tensors differently, and
a runtime need not report names at all.

## Prepare the frame with `Image`

`encode/2` receives a `BB.Estimator.ObjectDetection.Codec.Input`: the frame
and the estimator's score threshold. Prepare the frame with
`Image.prepare/2`, and keep the transform it returns and the threshold as the
context `decode/3` will be given:

```elixir
@impl BB.Inference.ModelCodec
def encode(%Input{frame: frame, score_threshold: threshold}, state) do
  with {:ok, tensor, transform} <- Image.prepare(frame, state.spec) do
    {:ok, %{state.spec.name => tensor}, {transform, threshold}}
  end
end
```

Always use `Image` rather than converting the frame yourself. It hands the
colour conversion, resizing, normalisation and quantisation to the model's
runtime, which uses the tools that suit it: `BB.Inference.OpenCV` does it in
OpenCV, in about two milliseconds for a 768×576 frame, and
`BB.Inference.TFLite` in Nx. Converting the frame yourself would tie the
codec to one set of tools.

## Decode to frame pixels

`decode/3` returns every candidate scoring at least the threshold, as
`BB.Message.Vision.Detections.Detection` structs, with:

- `class` - the model's class index, an integer;
- `score` - a float from `0.0` to `1.0`;
- `box` - `{x1, y1, x2, y2}`, the top-left and bottom-right corners, in
  **frame** pixels;
- `label` left as `nil`. The estimator adds labels from the model's `labels`.

The model gives boxes in its own input's pixels. Map them back with
`Image.to_frame/2` and the transform from `encode/2`, which undoes the
resize or letterbox and clips the box to the frame:

```elixir
@impl BB.Inference.ModelCodec
def decode(outputs, {transform, threshold}, %{output: output}) do
  tensor = Map.fetch!(outputs, output.name)
  binary = Nx.to_binary(tensor)
  type = Nx.type(tensor)
  value = &Quantisation.value(binary, &1, type, output.quantisation, output.shape)

  detections =
    for row <- 0..(div(Nx.size(tensor), 6) - 1)//1,
        base = row * 6,
        score = value.(base + 4),
        score >= threshold do
      {centre_x, centre_y} = {value.(base), value.(base + 1)}
      {half_width, half_height} = {value.(base + 2) / 2, value.(base + 3) / 2}

      box =
        {centre_x - half_width, centre_y - half_height, centre_x + half_width,
         centre_y + half_height}

      %Detection{
        class: trunc(value.(base + 5)),
        score: score |> max(0.0) |> min(1.0) |> Kernel.*(1.0),
        box: Image.to_frame(box, transform)
      }
    end

  {:ok, detections}
end
```

The score is clamped and made a float because the published message refuses
anything else.

## Read only what you need

A detector's output is mostly candidates below the threshold. Read it value
by value from the tensor's binary with `BB.Inference.Quantisation.value/5`,
and reject a row as soon as its score fails. Don't convert the whole tensor
with Nx first.

`value/5` also dequantises. A quantised model gives raw integers - the
runtime reports their scale and zero point but never converts them - and
`value/5` returns the real value of each element it reads, from the tensor's
`quantisation` in the description. For a model that isn't quantised,
`quantisation` is `nil` and the value comes back as it is, so the same code
reads both.

YOLOX's codec goes further: it reads a row's objectness first and skips the
row's 80 class scores unless that passes.

## Say whether suppression is still needed

A model that ends in its own non-maximum suppression gives one box per
object. One that doesn't gives several overlapping candidates for each.
`nms?/1` tells the estimator which:

```elixir
@impl BB.Estimator.ObjectDetection.Codec
def nms?(_state), do: true
```

With `true`, the estimator suppresses overlapping candidates itself, by its
`nms_threshold`, keeping the highest scoring whatever their class. Don't
suppress in the codec as well.

## Test it

Test `fit/2` and `decode/3` without a model, from a hand-built description
and output tensor. Use a quantised output, so the test covers dequantising,
and a frame bigger than the input, so it covers mapping back:

```elixir
test "decodes a quantised row into frame pixels" do
  description = %Description{
    inputs: [%Tensor{name: "images", shape: {1, 64, 64, 3}, type: {:u, 8}}],
    outputs: [
      %Tensor{
        name: "rows",
        shape: {1, 2, 6},
        type: {:u, 8},
        quantisation: %Quantisation{scale: 0.5, zero_point: 0}
      }
    ]
  }

  {:ok, opts} = Spark.Options.validate([], CentreRows.options_schema())
  {:ok, state} = CentreRows.fit(description, opts)

  frame = %Frame{
    format: {:raw, :I420},
    width: 128,
    height: 128,
    data: :binary.copy(<<0>>, 128 * 128) <> :binary.copy(<<128>>, div(128 * 128, 2))
  }

  {:ok, %{"images" => _}, context} =
    CentreRows.encode(%Input{frame: frame, score_threshold: 0.3}, state)

  # Row 0: centre (16, 16), 8x8, score 1.0 (raw 2 * 0.5), class 3.
  # Row 1: score 0.0, below the threshold.
  rows = Nx.tensor([[[32, 32, 16, 16, 2, 6], [0, 0, 0, 0, 0, 0]]], type: :u8)

  assert {:ok, [detection]} = CentreRows.decode(%{"rows" => rows}, context, state)
  assert detection.class == 3
  assert detection.score == 1.0
  assert detection.box == {24.0, 24.0, 40.0, 40.0}
end
```

Then test against a real artefact, which is the only way to catch a wrong
convention or a misread layout: both produce plausible-looking numbers.
Declare the real model on a test robot, add the `bb_inference` compiler to
your test build so the artefact is fetched, and run the codec on an image
whose right answer is published:

```elixir
# mix.exs
compilers: compilers(Mix.env()),

defp compilers(:test), do: Mix.compilers() ++ [:bb_inference]
defp compilers(_), do: Mix.compilers()
```

```elixir
start_supervised!(TestRobot)
{:ok, loaded} = BB.Inference.loaded_model(TestRobot, :detector)

{:ok, candidates} =
  BB.Inference.infer(TestRobot, loaded, %Input{frame: frame, score_threshold: 0.3})

detections = BB.Estimator.ObjectDetection.suppress(candidates, 0.3, 0.45)
```

Assert the classes found, scores within a couple of hundredths of the
published ones, and boxes within a few pixels of where the objects are.
`bb_estimator_yolo`'s tests do this with YOLOX's own test image and the
scores Megvii publish for it, fetching the image through `bb_inference`'s
download cache rather than keeping it in the repository.
