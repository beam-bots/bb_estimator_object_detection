<!--
SPDX-FileCopyrightText: 2026 James Harton

SPDX-License-Identifier: Apache-2.0
-->

# Error Types Reference

The structured error types this package defines. Each implements the
`BB.Error.Severity` protocol.

The estimator itself stops on errors defined by `bb_inference`:

- `BB.Error.State.Inference.ModelNotRunning` when its model isn't running,
  as in simulation by default;
- `BB.Error.State.Inference.ModelUnavailable` when the model stops while the
  estimator waits for it. Its `reason` carries the cause, such as a
  `BB.Error.Invalid.Inference.CodecMismatch`.

It also stops on any error the codec or runtime returns during inference.

## Invalid Errors

**Class:** `:invalid`

### BoxOutsideFrame

A detection's box extends beyond the frame it was found in.
`BB.Message.Vision.Detections`'s `validate/1` returns it, and so does
`BB.Message.new/4`, for a message with a box outside `0.0..width` or
`0.0..height`. The estimator clips every box to the frame, so this means a
detections message built some other way.

**Module:** `BB.Error.Invalid.Vision.BoxOutsideFrame`

**Fields:**

| Field | Type | Description |
|-------|------|-------------|
| `box` | `{float, float, float, float}` | The box, as `{x1, y1, x2, y2}` |
| `height` | `pos_integer` | The frame's height in pixels |
| `width` | `pos_integer` | The frame's width in pixels |

**Severity:** `:error`
