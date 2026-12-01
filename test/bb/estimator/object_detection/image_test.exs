# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Estimator.ObjectDetection.ImageTest do
  use ExUnit.Case, async: true

  alias BB.Estimator.ObjectDetection.Image
  alias BB.Estimator.ObjectDetection.Image.Transform
  alias BB.Estimator.ObjectDetection.Test.Frames
  alias BB.Inference.Description.Tensor
  alias BB.Inference.Quantisation
  alias BB.Message.Camera.Frame

  @red {0, 0, 255}

  describe "spec/2" do
    test "reads NCHW and NHWC layouts from the shape" do
      assert {:ok, %{layout: :nchw, width: 40, height: 30}} =
               Image.spec(tensor({1, 3, 30, 40}, {:f, 32}), opts())

      assert {:ok, %{layout: :nhwc, width: 40, height: 30}} =
               Image.spec(tensor({1, 30, 40, 3}, {:f, 32}), opts())
    end

    test "says what it expected of a shape that isn't an image" do
      assert {:error, message} = Image.spec(tensor({1, 3, nil, nil}, {:f, 32}), opts())
      assert message =~ "{1, 3, height, width} or {1, height, width, 3}, with a fixed height"

      assert {:error, _message} = Image.spec(tensor({1, 4, 30, 40}, {:f, 32}), opts())
    end

    test "says what it expected of a type it can't produce" do
      assert {:error, message} = Image.spec(tensor({1, 30, 40, 3}, {:f, 16}), opts())
      assert message =~ "u8, s8 or f32, not {:f, 16}"
    end

    test "refuses per-axis input quantisation" do
      tensor = %{
        tensor({1, 30, 40, 3}, {:u, 8})
        | quantisation: %Quantisation{scale: [1.0, 1.0, 1.0], zero_point: [0, 0, 0], axis: 3}
      }

      assert {:error, message} = Image.spec(tensor, opts())
      assert message =~ "per tensor, not per axis"
    end
  end

  describe "prepare/2" do
    test "orders channels as the model takes them" do
      frame = frame(8, 8, @red)

      assert [r, _g, b] = first_pixel(frame, tensor({1, 8, 8, 3}, {:f, 32}), colour: :rgb)
      assert r > 240 and b < 15

      assert [b, _g, r] = first_pixel(frame, tensor({1, 8, 8, 3}, {:f, 32}), colour: :bgr)
      assert r > 240 and b < 15
    end

    test "lays out NCHW channel by channel" do
      {:ok, spec} = Image.spec(tensor({1, 3, 8, 8}, {:f, 32}), opts(colour: :rgb))
      {:ok, image, _transform} = Image.prepare(frame(8, 8, @red), spec)

      assert Nx.shape(image) == {1, 3, 8, 8}
      assert Nx.to_number(image[[0, 0, 4, 4]]) > 240
      assert Nx.to_number(image[[0, 2, 4, 4]]) < 15
    end

    test "normalises each channel by its own mean and standard deviation" do
      frame = frame(8, 8, {255, 255, 255})

      [r, g, b] =
        first_pixel(frame, tensor({1, 8, 8, 3}, {:f, 32}),
          mean: {255.0, 127.5, 0.0},
          std: {1.0, 127.5, 255.0}
        )

      assert_in_delta r, 0.0, 1.0
      assert_in_delta g, 1.0, 0.02
      assert_in_delta b, 1.0, 0.02
    end

    test "quantises into the input's type, with its scale and zero point" do
      tensor = %{
        tensor({1, 8, 8, 3}, {:s, 8})
        | quantisation: %Quantisation{scale: 1 / 255, zero_point: -128}
      }

      # (255 / 255) / (1 / 255) - 128 = 127; 0 maps to -128.
      [r, g, b] = first_pixel(frame(8, 8, @red), tensor, std: 255.0)
      assert r >= 120
      assert g <= -120 and b <= -120
    end

    test "saturates rather than wrapping" do
      [r, _g, _b] = first_pixel(frame(8, 8, @red), tensor({1, 8, 8, 3}, {:u, 8}), std: 0.5)
      assert r == 255
    end

    test "stretches to fill, and maps model pixels back to frame pixels" do
      {:ok, spec} = Image.spec(tensor({1, 10, 20, 3}, {:u, 8}), opts(resize: :stretch))
      {:ok, _image, transform} = Image.prepare(frame(40, 40, @red), spec)

      assert Image.to_frame({5, 5, 10, 10}, transform) == {10.0, 20.0, 20.0, 40.0}
    end

    test "letterboxes from the top left, padding the rest" do
      {:ok, spec} =
        Image.spec(tensor({1, 20, 20, 3}, {:u, 8}), opts(resize: :letterbox, pad: 114))

      {:ok, image, transform} = Image.prepare(frame(40, 20, @red), spec)

      # 40x20 fits 20x10, leaving rows 10 to 19 as padding.
      assert image[[0, 15, 5]] |> Nx.to_flat_list() == [114, 114, 114]
      assert image[[0, 5, 5]] |> Nx.to_flat_list() |> hd() > 240
      assert Image.to_frame({0, 0, 20, 10}, transform) == {+0.0, +0.0, 40.0, 20.0}
    end

    test "letterboxes in the centre" do
      {:ok, spec} =
        Image.spec(
          tensor({1, 20, 20, 3}, {:u, 8}),
          opts(resize: :letterbox, letterbox_align: :centre, pad: 0)
        )

      {:ok, image, transform} = Image.prepare(frame(40, 20, @red), spec)

      # 20x10, five rows of padding above and five below.
      assert image[[0, 2, 5]] |> Nx.to_flat_list() == [0, 0, 0]
      assert image[[0, 10, 5]] |> Nx.to_flat_list() |> hd() > 240
      assert image[[0, 17, 5]] |> Nx.to_flat_list() == [0, 0, 0]
      assert Image.to_frame({0, 5, 20, 15}, transform) == {+0.0, +0.0, 40.0, 20.0}
    end

    test "refuses a frame that isn't I420" do
      {:ok, spec} = Image.spec(tensor({1, 8, 8, 3}, {:u, 8}), opts())
      frame = %{frame(8, 8, @red) | format: {:raw, :RGB}}

      assert {:error, {:unsupported_format, {:raw, :RGB}}} = Image.prepare(frame, spec)
    end
  end

  test "to_frame/2 clips boxes to the frame" do
    transform = %Transform{
      scale_x: 2.0,
      scale_y: 2.0,
      offset_x: 0,
      offset_y: 0,
      width: 10,
      height: 10
    }

    assert Image.to_frame({-3, -3, 20, 20}, transform) == {+0.0, +0.0, 10.0, 10.0}
  end

  describe "options_schema/1" do
    test "takes a codec's defaults over the generic ones" do
      schema = Image.options_schema(colour: :bgr, pad: 114)
      {:ok, opts} = Spark.Options.validate([], schema)

      assert opts[:colour] == :bgr
      assert opts[:pad] == 114
      assert opts[:mean] == {0.0, 0.0, 0.0}
    end

    test "refuses a zero standard deviation" do
      assert {:error, error} = Spark.Options.validate([std: 0], Image.options_schema())
      assert Exception.message(error) =~ "non-zero"
    end
  end

  defp first_pixel(frame, tensor, opts) do
    {:ok, spec} = Image.spec(tensor, opts(opts))
    {:ok, image, _transform} = Image.prepare(frame, spec)
    image[[0, 0, 0]] |> Nx.to_flat_list()
  end

  defp opts(overrides \\ []) do
    {:ok, opts} = Spark.Options.validate(overrides, Image.options_schema())
    opts
  end

  defp tensor(shape, type), do: %Tensor{name: "image", shape: shape, type: type}

  defp frame(width, height, bgr) do
    %Frame{
      format: {:raw, :I420},
      width: width,
      height: height,
      data: Frames.solid(width, height, bgr)
    }
  end
end
