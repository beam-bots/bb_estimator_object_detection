<!--
SPDX-FileCopyrightText: 2026 James Harton

SPDX-License-Identifier: Apache-2.0
-->

# AGENTS.md

Guidance for coding agents working on `bb_estimator_object_detection`.

## What this package is

The `:object_detection` task for `bb_inference`: a generic estimator for
camera frames, the task's codec contract, a brandless codec for models that
end in their own suppression, and the detections message. Image preparation
lives in `bb_inference` (`BB.Inference.Image`), carried out by each model's
runtime. Brand-specific codecs live elsewhere
(`bb_estimator_yolo`).

## Architecture

```
lib/bb/estimator/object_detection.ex          # The estimator, and suppress/3
lib/bb/estimator/object_detection/
├── codec.ex                                  # The task contract: Input, nms?/1
├── final_detections.ex                       # Brandless codec
└── labels.ex                                 # COCO labels: coco80/0 and coco90/0
lib/bb/message/vision/detections.ex           # The message, and its BB.Camera.Annotation
lib/bb/message/vision/detections/detection.ex
lib/bb/error/invalid/vision/box_outside_frame.ex
```

User documentation is in `documentation/`, by Diátaxis: a tutorial, how-to
guides, an explanation in `topics/`, and reference pages for telemetry and
errors. Keep the telemetry reference in step with the span in
`object_detection.ex`.

## Design decisions worth not re-litigating

- **The estimator names only a model.** The codec comes from the model,
  because input conventions belong to the artefact. Changing artefact never
  touches the estimator.
- **Codecs call `BB.Inference.Image`; they never prepare images
  themselves.** The codec describes the preparation in a spec; the model's
  runtime carries it out with its own tools (OpenCV for
  `BB.Inference.OpenCV`, Nx for `BB.Inference.TFLite`). It used to live
  here as `BB.Estimator.ObjectDetection.Image` and moved so that other
  image tasks and other runtimes could share it.
- **Mean and standard deviation are per channel**, in the model's channel
  order. A single number applies to all three.
- **Decode returns frame pixels.** The codec owns the transform `prepare/2`
  returns, so it maps boxes back with `BB.Inference.Image.to_frame/2`; the
  estimator never needs to know how the frame was resized.
- **The score threshold travels in the encode input** (`Codec.Input`), so a
  codec can skip rows lazily without the generic `decode/3` taking options.
- **Suppression is class-agnostic.** It matches YOLOX's own
  post-processing, which is what produced YOLOX's published result on its
  test image; per-class suppression keeps a "cat" over a "dog" there.
- **The estimator stops with `{:shutdown, error}`** when it can't get its
  model or inference fails, after logging one line: restarted and counted
  like a crash, without a crash report carrying the codec's state. In
  simulation, with the model omitted, that means the estimator never starts
  and the robot latches in `:error`; the log says the model was omitted in
  simulation.
- **One message per frame, including empty ones,** with the frame's
  envelope, as in `bb_estimator_aruco`.
- **COCO labels ship here, in both orders.** `coco80/0` is `coco90/0` without
  its unused ids, so the two can't drift. They match YOLOX's
  `coco_classes.py` and the TFLite SSD's `labelmap.txt` exactly, spaces and
  all (`"traffic light"`).

## Testing notes

- The test build runs the `:bb_inference` compiler, so test robots' (fake)
  artefacts are placed as an application's would be.
- `BB.Inference.Test.ScriptedRuntime`, from `bb_inference`, reports what it
  was given and answers with fixed outputs, so the estimator tests check the
  whole path - image, codec, suppression, labels, message - without a real
  model. It prepares images in Nx, on the binary backend here, which is fine
  at test sizes.
- Frames come from `BB.Camera.Synthetic` with `clock: :external`; capture,
  then `assert_receive` the detections. The first OpenCV call in a fresh VM
  is slow, so `assert_receive_timeout` is raised to five seconds as an upper
  bound.

## Running things

```bash
BB_VERSION=local mix check --no-retry
```

## Licensing headers

Every source file carries an SPDX header. A new file credits the user you're
working for, from `git config user.name`, with the current year.
