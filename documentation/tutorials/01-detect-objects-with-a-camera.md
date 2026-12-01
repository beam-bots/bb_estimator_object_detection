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

## 1. A camera that replays a photo

Create an application:

```bash
mix new detector --sup
cd detector
```

Add Beam Bots, cameras and OpenCV to `deps` in `mix.exs`:

```elixir
defp deps do
  [
    {:bb, "~> 0.34"},
    {:bb_camera, "~> 0.3"},
    {:evision, "~> 1.1"}
  ]
end
```

Fetch them, and download the photo the camera will replay. It is the test
image YOLOX's authors publish: a dog, a bicycle and a car.

```bash
mix deps.get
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

Now the robot, in `lib/detector/robot.ex`. `BB.Camera.Synthetic` replays the
frames it is given, here five times a second:

```elixir
defmodule Detector.Robot do
  use BB

  @image Path.expand("../../priv/dog.jpg", __DIR__)
  @external_resource @image
  {width, height, frame} = Detector.Still.i420(@image)
  @width width
  @height height
  @frame frame

  topology do
    link :head do
      sensor :camera,
             {BB.Camera.Synthetic,
              width: @width, height: @height, clock: {:rate, 5}, frames: [@frame]}
    end
  end
end
```

The frame is read when the robot compiles, because the camera's frames are
part of its definition. `@external_resource` recompiles the robot if you
replace the photo.

Start the robot with the application, in `lib/detector/application.ex`:

```elixir
children = [Detector.Robot]
```

Start `iex -S mix` and read a frame:

```elixir
{:ok, session} = BB.Camera.Media.open(Detector.Robot, :camera, format: {:raw, :I420})
{:ok, frame} = BB.Camera.Media.next(session, 2_000)
{frame.frame_id, frame.payload.width, frame.payload.height, frame.payload.format}
# => {:camera, 768, 576, {:raw, :I420}}
:ok = BB.Camera.Media.close(session)
```

You have a camera. Quit IEx before the next step.

## 2. Declare a detection model

A model is declared on the robot with `bb_inference`, which also downloads it
when you build. Add the model's packages to `deps`:

```elixir
{:bb_inference, "~> 0.1"},
{:bb_inference_opencv, "~> 0.1"},
{:bb_estimator_object_detection, "~> 0.1"},
{:bb_estimator_yolo, "~> 0.1"}
```

- `bb_inference_opencv` is the runtime: it runs ONNX models through OpenCV.
- `bb_estimator_yolo` has the codec for YOLOX, which knows how to prepare a
  frame for the model and how to read its output.
- `bb_estimator_object_detection` is the estimator you will add in the next
  step, and the COCO labels.

Add the `bb_inference` compiler to `project` in `mix.exs`, so that building
fetches the model:

```elixir
compilers: Mix.compilers() ++ [:bb_inference],
```

The model is placed in `priv/bb_inference/`. It is a build product, so add
that to `.gitignore`:

```
/priv/bb_inference/
```

Now declare the model. Add `BB.Inference` to the robot's extensions and an
`inference` section:

```elixir
defmodule Detector.Robot do
  use BB, extensions: [BB.Inference]

  @image Path.expand("../../priv/dog.jpg", __DIR__)
  @external_resource @image
  {width, height, frame} = Detector.Still.i420(@image)
  @width width
  @height height
  @frame frame

  inference do
    model :detector do
      runtime BB.Inference.OpenCV
      source "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx"
      sha256 "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d"
      codec BB.Estimator.Yolo.YoloX
      labels BB.Estimator.ObjectDetection.Labels.coco80()
    end
  end

  topology do
    link :head do
      sensor :camera,
             {BB.Camera.Synthetic,
              width: @width, height: @height, clock: {:rate, 5}, frames: [@frame]}
    end
  end
end
```

The model's output names classes by number. `labels` turns those numbers into
names; YOLOX numbers the 80 COCO classes from 0, which is `coco80/0`.

Fetch and build:

```bash
mix deps.get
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

The model is running, and its codec has checked that it fits: one 416×416
image in, 3549 candidate rows of 85 numbers out. Quit IEx.

## 3. Find objects in the frames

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
its own path, `[:sensor, :head, :camera, :objects]`.

Start `iex -S mix`, subscribe, and wait for the next result:

```elixir
BB.subscribe(Detector.Robot, [:sensor, :head, :camera, :objects])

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

## 4. Watch it on the dashboard

`bb_liveview`'s dashboard previews a robot's cameras over WebRTC, and draws
any estimator result it knows how to draw over the video. Detections are one
of those.

Add the dashboard and a web server to `deps`. The `decimal` override is
needed by the WebRTC encoder's dependencies; see `bb_liveview`'s
[Preview cameras](https://hexdocs.pm/bb_liveview/preview-cameras.html) guide
for why.

```elixir
{:bb_liveview, "~> 0.5"},
{:bb_camera_webrtc, "~> 0.1"},
{:bandit, "~> 1.0"},
{:jason, "~> 1.4"},
{:phoenix_live_view, "~> 1.0"},
{:decimal, "~> 3.0", override: true}
```

A Phoenix application already has an endpoint and a router, and needs only
the `bb_dashboard` line below. This one has neither, so add a minimal pair.
`lib/detector_web/endpoint.ex`:

```elixir
defmodule DetectorWeb.Endpoint do
  use Phoenix.Endpoint, otp_app: :detector

  @session_options [store: :cookie, key: "_detector", signing_salt: "change me"]

  socket "/live", Phoenix.LiveView.Socket, websocket: [connect_info: [session: @session_options]]

  plug Plug.Static, at: "/__bb_assets__", from: {:bb_liveview, "priv/static"}, gzip: false
  plug Plug.Session, @session_options
  plug DetectorWeb.Router
end
```

`lib/detector_web/router.ex`:

```elixir
defmodule DetectorWeb.Router do
  use Phoenix.Router, helpers: false

  import Plug.Conn
  import Phoenix.Controller
  import Phoenix.LiveView.Router
  import BB.LiveView.Router

  pipeline :browser do
    plug :accepts, ["html"]
    plug :fetch_session
    plug :fetch_live_flash
    plug :put_root_layout, html: {BB.LiveView.Layouts, :root}
    plug :protect_from_forgery
    plug :put_secure_browser_headers
  end

  scope "/" do
    pipe_through :browser
    bb_dashboard "/", robot: Detector.Robot
  end
end
```

Configure the endpoint in `config/config.exs`:

```elixir
import Config

config :phoenix, :json_library, Jason

config :detector, DetectorWeb.Endpoint,
  adapter: Bandit.PhoenixAdapter,
  http: [ip: {127, 0, 0, 1}, port: 4000],
  server: true,
  pubsub_server: Detector.PubSub,
  live_view: [signing_salt: "change me too"],
  secret_key_base: String.duplicate("not a secret, only for trying this out ", 2)
```

These salts and key are fine for trying this out on your own machine; an
application you deploy reads real secrets at runtime.

Start the PubSub server and the endpoint alongside the robot, in
`lib/detector/application.ex`:

```elixir
children = [
  {Phoenix.PubSub, name: Detector.PubSub},
  Detector.Robot,
  DetectorWeb.Endpoint
]
```

Fetch and run:

```bash
mix deps.get
mix run --no-halt
```

If compiling `bb_camera_webrtc` fails with
`BB.Camera.Membrane.Source.__struct__/1 is undefined`, `bb_camera` was
compiled before Membrane was one of your dependencies, without the parts that
need it. Recompile it with `mix deps.compile bb_camera --force` and run
again.

Open <http://localhost:4000/> and choose the **Cameras** tab. Start the
preview of `:camera`. The photo plays with three yellow boxes over it, each
labelled with its class and score, in a layer named `objects` that you can
hide.

## Next steps

- [Use a different detection model](../how-to/use-a-different-detection-model.md) -
  run TFLite's SSD MobileNet, or another conversion of YOLOX, and set its
  input conventions and labels.
- [Write a detection codec](../how-to/write-a-detection-codec.md) - for a
  model family nothing reads yet.
- [How detection is split between estimator, codec and runtime](../topics/estimator-codec-and-runtime.md) -
  why the estimator names only a model.
- To use a webcam instead of the photo, replace the synthetic camera with
  `{BB.Camera.V4L, device: "/dev/video0"}` on Linux or
  `{BB.Camera.AVF, device: "default"}` on macOS - both need `ffmpeg`, and
  their own packages, `bb_camera_v4l` and `bb_camera_avf`. The estimator and
  the model stay as they are.
