# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Estimator.ObjectDetection.Labels do
  @moduledoc """
  The COCO class labels, in the two orders detection models index them, for
  a model's `labels`:

      model :detector do
        runtime BB.Inference.OpenCV
        source "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx"
        sha256 "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d"
        codec BB.Estimator.Yolo.YoloX
        labels BB.Estimator.ObjectDetection.Labels.coco80()
      end

  COCO defines 80 object classes but numbers them from 1 to 90, leaving ten
  ids unused. Models trained on it usually index their classes one of two
  ways:

  - **`coco80/0`** - the 80 classes numbered contiguously from 0. YOLOX and
    Ultralytics' YOLO models use this.
  - **`coco90/0`** - COCO's own ids, minus one, with the ten unused ids
    left in place as `"???"`. TensorFlow's detection models, such as the
    SSD MobileNet in TFLite's examples, use this; it is their
    `labelmap.txt` without its leading background entry.

  The two agree up to `"fire hydrant"` (index 10) and differ from there on,
  so the wrong list labels people, cars and bicycles correctly and most
  other things wrongly - a dog as a cat, a cup as a surfboard - rather than
  failing outright.

  Check the model's own label file when you can. Some keep a background
  class at index 0 - torchvision's detection models do - and neither list
  fits them as it is.
  """

  @unused "???"

  @coco90 [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    @unused,
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    @unused,
    "backpack",
    "umbrella",
    @unused,
    @unused,
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    @unused,
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    @unused,
    "dining table",
    @unused,
    @unused,
    "toilet",
    @unused,
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    @unused,
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush"
  ]

  @coco80 Enum.reject(@coco90, &(&1 == @unused))

  @doc """
  The 80 COCO classes, indexed contiguously from 0, as YOLOX and
  Ultralytics' models index them.
  """
  @spec coco80() :: [String.t()]
  def coco80, do: @coco80

  @doc """
  COCO's 90 class ids, indexed from 0 for id 1, with the unused ids as
  `"???"`, as TensorFlow's detection models index them.
  """
  @spec coco90() :: [String.t()]
  def coco90, do: @coco90
end
