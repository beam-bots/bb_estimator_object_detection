<!--
SPDX-FileCopyrightText: 2026 James Harton

SPDX-License-Identifier: Apache-2.0
-->

# Telemetry Events Reference

`BB.Estimator.ObjectDetection` emits one `:telemetry` span per frame it
examines.

## Span events

A span is emitted with `:telemetry.span/3`, which emits:

- `[..., :start]` - when work on the frame begins
- `[..., :stop]` - when it completes, whether or not inference succeeded
- `[..., :exception]` - when it raises

Every event's metadata also carries `:telemetry_span_context`, which pairs a
`:start` with its `:stop` or `:exception`.

## `[:bb, :estimator, :object_detection]`

Detecting objects in one frame: preparing it, running the model, decoding,
suppressing and labelling. Publishing the result happens after the span
ends. Frames in formats other than `{:raw, :I420}` are ignored without a
span.

**Start Measurements:**

| Key | Type | Description |
|-----|------|-------------|
| `monotonic_time` | `integer` | Monotonic time at start |
| `system_time` | `integer` | System time at start |

**Stop Measurements:**

| Key | Type | Description |
|-----|------|-------------|
| `duration` | `native_time` | Time spent on the frame |
| `monotonic_time` | `integer` | Monotonic time at completion |

**Metadata:**

| Key | Type | Description |
|-----|------|-------------|
| `model` | `atom` | The model's name in the robot's `inference` section |
| `path` | `[atom]` | The estimator's path, such as `[:sensor, :head, :camera, :objects]` |
| `robot` | `module` | Robot module |

**Stop Metadata (additional):**

| Key | Type | Description |
|-----|------|-------------|
| `detections` | `non_neg_integer` | Detections found, after suppression; `0` when inference failed |

A failed inference still ends in `:stop`, with `detections: 0`; the
estimator then logs the error and stops.

**Exception Measurements:**

| Key | Type | Description |
|-----|------|-------------|
| `duration` | `native_time` | Time spent before the exception |
| `monotonic_time` | `integer` | Monotonic time at the exception |

**Exception Metadata (additional):**

| Key | Type | Description |
|-----|------|-------------|
| `kind` | `atom` | `:error`, `:exit` or `:throw` |
| `reason` | `term` | The exception or reason |
| `stacktrace` | `list` | Stacktrace |

## Nested events

Inside each frame's span, `BB.Inference.infer/4` emits its own spans,
`[:bb, :inference, :encode]`, `[:bb, :inference, :run]` and
`[:bb, :inference, :decode]`, with `%{robot: robot, model: model}` metadata.
Their durations split a frame's time between preparing the frame, running
the model and reading its output. They are documented by `bb_inference`.

The estimator server that wraps every `BB.Estimator` emits its own events,
such as input-to-output latency; those are documented by `bb`.

## Example

```elixir
:telemetry.attach(
  "detection-timing",
  [:bb, :estimator, :object_detection, :stop],
  fn _event, %{duration: duration}, %{path: path, detections: count}, _config ->
    ms = System.convert_time_unit(duration, :native, :millisecond)
    IO.puts("#{inspect(path)}: #{count} detections in #{ms} ms")
  end,
  nil
)
```
