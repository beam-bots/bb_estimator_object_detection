<!--
SPDX-FileCopyrightText: 2026 James Harton

SPDX-License-Identifier: Apache-2.0
-->

# How detection is split between estimator, codec and runtime

Finding objects in a camera frame takes three pieces, each from a different
package:

- **The runtime** - `BB.Inference.OpenCV`, `BB.Inference.TFLite` - loads an
  artefact and runs it: tensors in, tensors out.
- **The codec** - `BB.Estimator.Yolo.YoloX`,
  `BB.Estimator.ObjectDetection.FinalDetections` - turns a frame into the
  artefact's input, and the artefact's output into detections.
- **The estimator** - `BB.Estimator.ObjectDetection` - takes frames from the
  camera, asks the model for detections, removes duplicates, names them and
  publishes them.

The runtime and codec are declared on the `model`; the estimator names the
model and nothing else. This page explains why the lines fall where they do.

## Conventions belong to the artefact

A detector is trained on images prepared one particular way: a channel
order, a size, letterboxed or stretched, pixels shifted and scaled by
particular amounts. It only works on images prepared the same way. Those
conventions aren't a property of the network, or of the runtime that runs
it. They are a property of the file.

Two artefacts of YOLOX-nano show it. Megvii's ONNX export takes BGR pixels
from 0 to 255, letterboxed into the top-left corner and padded with grey.
PINTO's TFLite conversion of the same network takes RGB, normalised with
ImageNet's per-channel mean and standard deviation. Same network, same
output layout, different input.

So the conventions are options to the codec, and the codec is declared on the
model, next to the `source` they describe. Change the artefact and you change
one declaration. The estimator doesn't know the conventions exist, so nothing
about it changes, and nor does anything else naming the model.

The alternative - options on the estimator - would put a description of a
file in a component that has never seen it, and every component using the
model would need the same options, kept in step by hand.

## The runtime only runs

A runtime reports what it can find out about the artefact - its inputs and
outputs, their shapes, types and quantisation - and then runs it on tensors
in the artefact's own types. It doesn't prepare images, and it doesn't
dequantise. For a quantised model it takes and gives raw integers.

That keeps a runtime small and the same for every task, and it puts the
conversion where it is cheap. Which brings us to images.

## Images are prepared by the runtime

Preparing a frame - converting colour, resizing, normalising, quantising - is
simple arithmetic on every pixel, but done naively it costs more than the
model: on Nx's default backend, which is pure Elixir, it takes far longer
than YOLOX-nano takes to run on a laptop CPU. Done with the right tools it
takes a couple of milliseconds, and the right tools depend on where the
model runs.

So every image codec calls `BB.Inference.Image` to prepare its frames, and
never does it itself. The codec says how - the artefact's colour order,
resize, mean and standard deviation - and the model's runtime does it:
`BB.Inference.OpenCV` in OpenCV while the frame is still a matrix,
`BB.Inference.TFLite` in Nx on whatever compiled backend the application
configures. Either way the camera's I420 becomes RGB or BGR, is resized,
then normalised and quantised together as one multiply-and-add per channel,
rounded and saturated to the model's type.

Because the codec asked for the frame to be prepared, it alone knows how the
frame was resized. It keeps the transform `Image` returns and maps boxes
back to frame pixels before handing them over, so the estimator never needs
to know.

Most of a detector's output candidates score below the threshold. The
codec reads each candidate's score first and skips the rest of its values
when the score is too low. `BB.Inference.Quantisation` dequantises values as
they are read, so the skipped ones are never converted. This is why the
score threshold is passed to the codec in its input.

## The estimator does what every detector needs

What is left is the same for every detection model: get frames, call the
model through its codec, remove duplicate boxes, attach labels, publish.

**Duplicates.** A detector that doesn't finish with its own suppression gives
several overlapping boxes for each object. The codec says whether its output
still needs suppressing; if it does, the estimator removes the lower scoring
of any two boxes overlapping by more than `nms_threshold`. A model that ends
in its own suppression, such as TFLite's SSD, says it doesn't, and its boxes
are published as they are.

**Suppression ignores class.** A detector often scores one object as two
similar classes from neighbouring cells - a dog and a cat. Suppressing per
class keeps both boxes, one on top of the other. Suppressing across classes
keeps only the more confident. It is also what YOLOX's own post-processing
does, and what produced YOLOX's published results; per-class suppression
gives a different answer on YOLOX's own test image.

**Labels** come from the model, not the codec, because they describe what the
artefact was trained on. The codec deals in class numbers.

**One message per frame.** The estimator publishes a
`BB.Message.Vision.Detections` for every frame it examines, empty or not,
stamped with the frame's capture time. An empty message says it looked and
saw nothing, which is different from not having looked; and the capture
time lets a consumer tell how old a result is however long the model took.

**It skips frames rather than falling behind.** The camera hands the
estimator its newest frame each time it finishes the last. A model slower
than the camera works on current scenes at the rate it can manage, and old
scenes never queue up. `:max_rate` slows it further when the model is
cheap enough to keep up but the CPU has other work: the request for the next
frame waits, so the frame examined is still the newest.

## Where a new model fits

Most new models need only a declaration: a runtime that loads the file, an
existing codec, the right conventions and labels. A new output layout needs a
codec, which is small - it describes one family of outputs and leans on
`Image` and `Quantisation` for the rest. Neither ever needs a change to the
estimator.

## Related guides

- [Detect objects with a camera](../tutorials/01-detect-objects-with-a-camera.md)
- [Use a different detection model](../how-to/use-a-different-detection-model.md)
- [Write a detection codec](../how-to/write-a-detection-codec.md)
