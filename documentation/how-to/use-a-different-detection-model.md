<!--
SPDX-FileCopyrightText: 2026 James Harton

SPDX-License-Identifier: Apache-2.0
-->

# Use a different detection model

The estimator names only a model, so changing model means changing the
`model` declaration in the robot's `inference` section and nothing else.
This guide covers what goes into that declaration for an artefact you
haven't used before. It assumes a robot already running
`BB.Estimator.ObjectDetection`, as in the
[tutorial](../tutorials/01-detect-objects-with-a-camera.md).

## Choose a runtime

The runtime loads and runs the artefact, and comes from its own package:

| Artefact | Runtime | Package |
|---|---|---|
| `.onnx` | `BB.Inference.OpenCV` | `bb_inference_opencv` |
| `.tflite` | `BB.Inference.TFLite` | `bb_inference_tflite` |

Install the package with `mix igniter.install`, for example
`mix igniter.install bb_inference_tflite`, and name the runtime with
`runtime`.

## Choose a codec

The codec prepares each frame for the artefact and reads the artefact's
output. Pick it by what the model outputs, not by its name:

- **The model ends in its own decode and non-maximum suppression** - such as
  TensorFlow's SSD models with `TFLite_Detection_PostProcess`, or an export
  giving one `{N, 6}` output of finished boxes: use
  `BB.Estimator.ObjectDetection.FinalDetections`, from this package.
- **YOLOX, exported without its decode step**, as Megvii publish it: use
  `BB.Estimator.Yolo.YoloX`, from `bb_estimator_yolo`.
- **Anything else**: [write a detection codec](write-a-detection-codec.md).

If you can't tell, declare the codec you think fits and start the robot. A
codec that doesn't fit says so; see [Read a codec mismatch](#read-a-codec-mismatch).

## Get the `sha256`

A model fetched from a URL must declare the SHA-256 of its artefact. Download
it once and hash it yourself:

```bash
curl -L -o yolox_nano.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx
sha256sum yolox_nano.onnx        # shasum -a 256 on macOS
```

A wrong hash fails the build, and the message gives the hash of what was
downloaded. Don't copy that into your robot without checking it: the point
of declaring a hash is that a changed or tampered artefact doesn't build.

## Take a model out of an archive

When the artefact is published inside a `.zip`, `.tar`, `.tar.gz` or `.tgz`,
declare the archive as the `source` and the file inside it as
`archive_member`. The `sha256` is that of the member, not the archive:

```bash
curl -L -o ssd.zip https://storage.googleapis.com/download.tensorflow.org/models/tflite/coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip
unzip -l ssd.zip
unzip -p ssd.zip detect.tflite | sha256sum
```

```elixir
model :detector do
  runtime BB.Inference.TFLite
  source "https://storage.googleapis.com/download.tensorflow.org/models/tflite/coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip"
  archive_member "detect.tflite"
  sha256 "e4b118e5e4531945de2e659742c7c590f7536f8d0ed26d135abcfe83b4779d13"
  codec {BB.Estimator.ObjectDetection.FinalDetections, mean: 127.5, std: 127.5}
  labels BB.Estimator.ObjectDetection.Labels.coco90()
end
```

## Set the input conventions

Different exports of the same network can expect different image
preparation. Megvii's YOLOX ONNX takes BGR pixels from 0 to 255,
letterboxed; PINTO's TFLite conversion of the same network takes RGB
normalised with ImageNet's mean and standard deviation. These conventions are options to the codec, given with
the codec on the model. Every image codec takes the same ones:

| Option | Values | Means |
|---|---|---|
| `colour` | `:rgb`, `:bgr` | The channel order the model takes |
| `resize` | `:stretch`, `:letterbox` | Fill the input ignoring aspect ratio, or fit it and pad the rest |
| `letterbox_align` | `:top_left`, `:centre` | Where a letterboxed image sits |
| `pad` | `0..255` | The grey level letterbox padding is filled with |
| `mean` | a number, or `{c1, c2, c3}` | Subtracted from each channel |
| `std` | a number, or `{c1, c2, c3}` | Each channel is divided by this after subtracting `mean` |

The model sees `(pixel - mean) / std`, for pixels from 0 to 255. `mean` and
`std` are per channel, in the order `colour` gives - so ImageNet's RGB values
stay in RGB order with `colour: :rgb`. One number applies to all three.

Each codec has defaults for the artefact it was written against. Override
only what your artefact does differently:

```elixir
codec {BB.Estimator.Yolo.YoloX,
       colour: :rgb, mean: {123.675, 116.28, 103.53}, std: {58.395, 57.12, 57.375}}
```

Find the conventions in the model's training or export code, or its model
card. A wrong convention rarely fails outright: the model runs and finds
less, with lower scores. If a model you expect to work finds little, check
these first.

Quantised inputs need nothing extra. The codec reads the input's scale and
zero point from the model and folds them into the same step. TensorFlow's
quantised SSD takes `mean: 127.5, std: 127.5` exactly as its float version
does.

## Pick the labels

`labels` maps the model's class numbers to names. For models trained on COCO,
`BB.Estimator.ObjectDetection.Labels` has both orders in use:

- `coco80/0` - the 80 classes numbered from 0. YOLOX and Ultralytics' models.
- `coco90/0` - COCO's own ids from 1 to 90, minus one, with ten unused ids
  left as `"???"`. TensorFlow's detection models, including the SSD above.

The two agree only up to `"fire hydrant"`. With the wrong one, people, cars
and bicycles are still labelled correctly and almost everything else is
labelled as something plausible and wrong: YOLOX's dog becomes a cat. When a
detection's label looks off but its box is right, suspect the label list.

For a model trained on other classes, give a list of strings in the model's
class order. A class with no entry is published with `label: nil`, and the
dashboard shows its number instead.

## Adjust the score threshold

The estimator publishes anything scoring at least `score_threshold`, `0.3`
by default. That suits YOLOX. If too many incorrect detections pass the
default, raise it. For example, TensorFlow's SSD MobileNet produces these
detections on YOLOX's test image at `0.3`:

```
bicycle 73%, car 66%, dog 64%, person 54%, car 45%, bicycle 45%, truck 44%, person 40%, car 38%, bicycle 37%
```

The image has one dog, one bicycle and one car. At `0.6` only those three
remain:

```elixir
estimator :objects, {BB.Estimator.ObjectDetection, model: :detector, score_threshold: 0.6}
```

Pick the threshold by watching the model on scenes like yours. Where the
codec leaves overlapping boxes to the estimator, `nms_threshold` (default
`0.45`) is the overlap above which the lower scoring of two boxes is dropped;
lower it if one object keeps two boxes.

## Read a codec mismatch

When the model loads, its codec checks that it fits. One that doesn't stops
the model, and the log says what the codec expected and what it found:

```
[error] Detector.Robot model :detector failed to load: BB.Estimator.ObjectDetection.FinalDetections does not fit model :detector. Expected: one image input, and either four outputs ({1, N, 4} boxes, {1, N} classes, {1, N} scores, {1} count) or one {N, 6} or {1, N, 6} output. Found: inputs images {1, 3, 416, 416} f32; outputs output {1, 3549, 85} f32.
[error] Detector.Robot object detection [:sensor, :head, :camera, :objects] can't start: Model :detector on Detector.Robot stopped before answering: ...
```

Here `FinalDetections` was declared on YOLOX: YOLOX's single
`{1, 3549, 85}` output is undecoded candidates, not finished boxes, so it
needs `BB.Estimator.Yolo.YoloX`. Compare `Found` with what each codec
expects, in its module documentation.

The model reports a `BB.Error.Invalid.Inference.CodecMismatch` and the robot
goes to `:error`. Fix the declaration and restart.

A codec that fits but runs on the wrong conventions produces no error at all;
see [Set the input conventions](#set-the-input-conventions).

## In simulation

Models don't run when the robot is started in simulation unless declared with
`simulation :start`. Without it the estimator can't start, logs that it
can't, and the robot goes to `:error`.
