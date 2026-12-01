<!--
SPDX-FileCopyrightText: 2026 James Harton

SPDX-License-Identifier: Apache-2.0
-->

# Detect objects with a camera

In this tutorial you will build a robot whose camera finds objects in what it
sees. You will start with a camera that replays a photo, so no webcam is
needed, declare the YOLOX-nano detection model, run the estimator over the
camera's frames, read what it finds in IEx, and then watch the boxes drawn
over the camera's preview in the `bb_liveview` dashboard.

You need Elixir 1.19 or later, and a network connection for the first build,
which downloads the model.

## 1. Create the project

The project is generated with [Igniter](https://hex.pm/packages/igniter).
Install its `igniter_new` archive if you haven't already:

```bash
mix archive.install hex igniter_new
```

Create the project with every package this tutorial uses:

```bash
mix igniter.new detector \
  --install bb,bb_camera,evision,bb_inference_opencv,bb_estimator_yolo,bb_liveview,bb_camera_webrtc \
  --auto-phoenix --backend binary --yes
cd detector
mix deps.get
```

`--auto-phoenix` adds Phoenix's own dependencies after the others have been
fetched, so `mix deps.get` fetches those.

The packages are:

- `bb` and `bb_camera`: Beam Bots and its cameras.
- `evision`: OpenCV, which you will use to load a photo.
- `bb_inference_opencv`: the runtime that runs ONNX models through OpenCV.
- `bb_estimator_yolo`: the codec for YOLOX, which knows how to prepare a
  frame for the model and how to read its output. It brings in
  `bb_estimator_object_detection`, the estimator you will add in step 4.
- `bb_liveview` and `bb_camera_webrtc`: the dashboard, and its camera
  previews.

Their installers set the project up:

- `lib/detector/robot.ex` is a robot, `Detector.Robot`, started with the
  application. It already uses the `BB.Inference` extension.
- `mix.exs` runs the `bb_inference` compiler, which downloads models when you
  build, and `.gitignore` leaves out `priv/bb_inference/`, where they go.
- `--auto-phoenix` turns the project into a Phoenix application with the
  dashboard at `/`.
- `--backend binary` answers `bb`'s question about which Nx backend to use.
  The model runs in OpenCV, so a fast Nx backend isn't needed here.

The installers also print notices. One of them is the YOLOX model
declaration you will use in step 3.

## 2. A camera that replays a photo

Download the photo the camera will replay. It is the test image YOLOX's
authors publish: a dog, a bicycle and a car.

```bash
mkdir -p priv
curl -L -o priv/dog.jpg https://raw.githubusercontent.com/Megvii-BaseDetection/YOLOX/main/assets/dog.jpg
```

Cameras in Beam Bots deliver raw I420 frames. Put this module in
`lib/detector/still.ex` to turn the photo into one:

```elixir
defmodule Detector.Still do
  @moduledoc "Turns an image file into one raw I420 camera frame."

  def i420(path) do
    image = Evision.imread(path)
    {height, width, _channels} = image.shape

    # I420 halves the colour planes in each direction, so both sides must be even.
    width = div(width, 2) * 2
    height = div(height, 2) * 2

    data =
      image
      |> Evision.resize({width, height})
      |> Evision.cvtColor(Evision.Constant.cv_COLOR_BGR2YUV_I420())
      |> Evision.Mat.to_binary()

    {width, height, data}
  end
end
```

Now give the robot a camera. In `lib/detector/robot.ex`, read the frame
below the `use BB` line:

```elixir
@image Path.expand("../../priv/dog.jpg", __DIR__)
@external_resource @image
{width, height, frame} = Detector.Still.i420(@image)
@width width
@height height
@frame frame
```

and add a camera to the `base_link` link the installer created.
`BB.Camera.Synthetic` replays the frames it is given, here five times a
second:

```elixir
topology do
  link :base_link do
    sensor :camera,
           {BB.Camera.Synthetic,
            width: @width, height: @height, clock: {:rate, 5}, frames: [@frame]}
  end
end
```

The frame is read when the robot compiles, because the camera's frames are
part of its definition. `@external_resource` recompiles the robot if you
replace the photo.

Start `iex -S mix` and read a frame:

```elixir
{:ok, session} = BB.Camera.Media.open(Detector.Robot, :camera, format: {:raw, :I420})
{:ok, frame} = BB.Camera.Media.next(session, 2_000)
{frame.frame_id, frame.payload.width, frame.payload.height, frame.payload.format}
# => {:camera, 768, 576, {:raw, :I420}}
:ok = BB.Camera.Media.close(session)
```

You have a camera. Quit IEx before the next step.

## 3. Declare a detection model

Add an `inference` section to the robot, below the frame attributes. This is
the declaration `bb_estimator_yolo`'s installer printed, with `labels` added:

```elixir
inference do
  model :detector do
    runtime BB.Inference.OpenCV
    source "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx"
    sha256 "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d"
    codec BB.Estimator.Yolo.YoloX
    labels BB.Estimator.ObjectDetection.Labels.coco80()
  end
end
```

The model's output names classes by number. `labels` turns those numbers into
names; YOLOX numbers the 80 COCO classes from 0, which is `coco80/0`.

Build:

```bash
mix compile
```

The build ends by downloading the 3.6 MB model, checking it against its
`sha256` and placing it:

```
bb_inference: placed Detector.Robot model :detector at .../priv/bb_inference/Detector.Robot/detector.onnx
```

Later builds, and other projects declaring the same URL, use a cache in
`~/.cache/bb_inference` rather than downloading it again.

Start `iex -S mix` and ask for the loaded model:

```elixir
{:ok, loaded} = BB.Inference.loaded_model(Detector.Robot, :detector)
BB.Inference.Description.summary(loaded.description)
# => "inputs images {1, 3, 416, 416} f32; outputs output {1, 3549, 85} f32"
```

The model has loaded, and the codec recognises its input and output shapes.
It takes one 416×416 image and returns 3549 possible detections, each
represented by 85 numbers. Quit IEx.

## 4. Find objects in the frames

Nest the estimator inside the camera sensor. It names the model and nothing
else:

```elixir
sensor :camera,
       {BB.Camera.Synthetic,
        width: @width, height: @height, clock: {:rate, 5}, frames: [@frame]} do
  estimator :objects, {BB.Estimator.ObjectDetection, model: :detector}
end
```

The camera hands the estimator its newest frame each time the estimator is
ready for one. The estimator runs the model and publishes what it found at
its own path, `[:sensor, :base_link, :camera, :objects]`.

Start `iex -S mix`, subscribe, and wait for the next result:

```elixir
BB.subscribe(Detector.Robot, [:sensor, :base_link, :camera, :objects])

receive do
  {:bb, _path, %BB.Message{payload: %BB.Message.Vision.Detections{detections: detections}}} ->
    for d <- detections, do: {d.label, Float.round(d.score, 2), d.box}
end
```

```elixir
[
  {"dog", 0.85, {133.32493758445094, 207.39741300531492, 325.0719675810013, 543.4790459696701}},
  {"bicycle", 0.81, {71.03921100029615, 136.56537512543306, 571.9494740207375, 423.11163152270404}},
  {"car", 0.8, {466.6876513168017, 78.56699950429238, 693.5624472784508, 171.0913209960081}}
]
```

Those are the scores YOLOX's authors publish for YOLOX-nano on this image.
Each box is `{x1, y1, x2, y2}` in the frame's own pixels: the dog low on the
left, the bicycle across the middle, the car - the white truck - at the top
right.

The estimator publishes one `BB.Message.Vision.Detections` for every frame it
examines, highest score first, even when it finds nothing. The message is
stamped with the frame's capture time, not the time detection finished.

Quit IEx.

## 5. Watch it on the dashboard

`bb_liveview`'s dashboard previews a robot's cameras over WebRTC, and draws
any estimator result it knows how to draw over the video. Detections are one
of those. The installers have already set the dashboard up, so start the
server:

```bash
mix phx.server
```

Open <http://localhost:4000/> and choose the **Cameras** tab. Start the
preview of `:camera`. The photo plays with three boxes over it, each labelled
with its class and score, in a layer named `objects` that you can hide.

## Next steps

- [Use a different detection model](../how-to/use-a-different-detection-model.md) -
  run TFLite's SSD MobileNet, or another conversion of YOLOX, and set its
  input conventions and labels.
- [Write a detection codec](../how-to/write-a-detection-codec.md) - for a
  model family nothing reads yet.
- [How detection is split between estimator, codec and runtime](../topics/estimator-codec-and-runtime.md) -
  why the estimator names only a model.
- To use a webcam instead of the photo, install its driver with
  `mix igniter.install bb_camera_v4l` on Linux or
  `mix igniter.install bb_camera_avf` on macOS, and replace the synthetic
  camera as the installer's notice shows. Both drivers need `ffmpeg`. The
  estimator and the model stay as they are.
