# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Estimator.ObjectDetection.Image do
  @moduledoc """
  Turns a camera frame into a model's image input, and model coordinates back
  into frame coordinates. Every image codec calls this rather than doing its
  own conversion.

  A codec takes the image conventions as options, with its own defaults, by
  merging `options_schema/1` into its `c:BB.Inference.ModelCodec.options_schema/0`:

      def options_schema do
        Spark.Options.new!(Image.options_schema(colour: :bgr, resize: :letterbox, pad: 114))
      end

  In `c:BB.Inference.ModelCodec.fit/2` it builds a spec from the model's
  input tensor with `spec/2`, and in `c:BB.Inference.ModelCodec.encode/2` it
  calls `prepare/2` with the frame.

  ## The conversion

  All in OpenCV, while the image is still a matrix - doing any of it in Nx's
  binary backend costs hundreds of milliseconds a frame:

  1. I420 to RGB or BGR (`:colour`).
  2. Resize to the model's input: `:stretch` to fill it, or `:letterbox` to
     fit it keeping the aspect ratio, padded with grey `:pad`, aligned
     `:top_left` or `:centre` (`:letterbox_align`).
  3. Normalise each channel: the model sees `(pixel - mean) / std`, with
     `:mean` and `:std` given per channel in the model's channel order, or
     as one number for all three.
  4. Quantise, if the input tensor is quantised: `real / scale + zero_point`,
     rounded and saturated to the tensor's type.

  Steps 3 and 4 are one affine step per channel, applied as OpenCV converts
  the element type. The result is laid out NCHW or NHWC to match the tensor's
  shape.
  """

  alias BB.Inference.Description.Tensor
  alias BB.Inference.Quantisation
  alias BB.Message.Camera.Frame
  alias Evision.Constant

  defmodule Spec do
    @moduledoc "How to prepare frames for one model input; built by `BB.Estimator.ObjectDetection.Image.spec/2`."

    defstruct [
      :name,
      :width,
      :height,
      :layout,
      :type,
      :colour,
      :resize,
      :letterbox_align,
      :pad,
      :alpha,
      :beta
    ]

    @type t :: %__MODULE__{
            name: String.t(),
            width: pos_integer(),
            height: pos_integer(),
            layout: :nchw | :nhwc,
            type: Nx.Type.t(),
            colour: :rgb | :bgr,
            resize: :stretch | :letterbox,
            letterbox_align: :top_left | :centre,
            pad: 0..255,
            alpha: {float(), float(), float()},
            beta: {float(), float(), float()}
          }
  end

  defmodule Transform do
    @moduledoc """
    Maps model-input pixels back to frame pixels:
    `frame_x = (x - offset_x) * scale_x`, and likewise for `y`.
    """

    defstruct [:scale_x, :scale_y, :offset_x, :offset_y, :width, :height]

    @type t :: %__MODULE__{
            scale_x: float(),
            scale_y: float(),
            offset_x: number(),
            offset_y: number(),
            width: pos_integer(),
            height: pos_integer()
          }
  end

  @supported_types [{:u, 8}, {:s, 8}, {:f, 32}]

  @doc """
  The image convention options, with `defaults` overriding the generic ones.
  """
  @spec options_schema(keyword()) :: keyword()
  def options_schema(defaults \\ []) do
    [
      colour: [
        type: {:in, [:rgb, :bgr]},
        default: Keyword.get(defaults, :colour, :rgb),
        doc: "The channel order the model takes."
      ],
      resize: [
        type: {:in, [:stretch, :letterbox]},
        default: Keyword.get(defaults, :resize, :stretch),
        doc: """
        `:stretch` to fill the model's input, ignoring the aspect ratio, or
        `:letterbox` to fit it, keeping the aspect ratio and padding the rest.
        """
      ],
      letterbox_align: [
        type: {:in, [:top_left, :centre]},
        default: Keyword.get(defaults, :letterbox_align, :top_left),
        doc: "Where a letterboxed image sits in the model's input."
      ],
      pad: [
        type: {:in, 0..255},
        default: Keyword.get(defaults, :pad, 0),
        doc: "The grey level letterbox padding is filled with."
      ],
      mean: [
        type: {:custom, __MODULE__, :validate_channels, [:mean]},
        default: Keyword.get(defaults, :mean, 0.0),
        doc: """
        Subtracted from each channel before dividing by `:std`: one number,
        or `{c1, c2, c3}` in the model's channel order.
        """
      ],
      std: [
        type: {:custom, __MODULE__, :validate_channels, [:std]},
        default: Keyword.get(defaults, :std, 1.0),
        doc: """
        Each channel is divided by this after subtracting `:mean`: one
        number, or `{c1, c2, c3}` in the model's channel order.
        """
      ]
    ]
  end

  @doc false
  @spec validate_channels(term(), :mean | :std) ::
          {:ok, {float(), float(), float()}} | {:error, String.t()}
  def validate_channels(value, kind) when is_number(value),
    do: validate_channels({value, value, value}, kind)

  def validate_channels({a, b, c}, :std) when is_number(a) and is_number(b) and is_number(c) do
    if a != 0 and b != 0 and c != 0,
      do: {:ok, {a * 1.0, b * 1.0, c * 1.0}},
      else: {:error, "expected std to be non-zero, got: #{inspect({a, b, c})}"}
  end

  def validate_channels({a, b, c}, :mean) when is_number(a) and is_number(b) and is_number(c),
    do: {:ok, {a * 1.0, b * 1.0, c * 1.0}}

  def validate_channels(value, kind),
    do:
      {:error, "expected #{kind} to be a number or a three-element tuple, got: #{inspect(value)}"}

  @doc """
  Build a spec for preparing frames for `tensor`, an image input of shape
  `{1, 3, height, width}` (NCHW) or `{1, height, width, 3}` (NHWC), of type
  `u8`, `s8` or `f32`. `opts` are the image options, validated.

  On a tensor it can't prepare, returns a sentence saying what it expected.
  """
  @spec spec(Tensor.t(), keyword()) :: {:ok, Spec.t()} | {:error, String.t()}
  def spec(%Tensor{} = tensor, opts) do
    with {:ok, layout, width, height} <- layout(tensor.shape),
         :ok <- supported_type(tensor.type),
         {:ok, alpha, beta} <- affine(opts, tensor.quantisation) do
      {:ok,
       %Spec{
         name: tensor.name,
         width: width,
         height: height,
         layout: layout,
         type: tensor.type,
         colour: Keyword.fetch!(opts, :colour),
         resize: Keyword.fetch!(opts, :resize),
         letterbox_align: Keyword.fetch!(opts, :letterbox_align),
         pad: Keyword.fetch!(opts, :pad),
         alpha: alpha,
         beta: beta
       }}
    end
  end

  @doc """
  Convert a `{:raw, :I420}` frame into the model's input tensor, with the
  transform that maps the model's pixels back to the frame's.
  """
  @spec prepare(Frame.t(), Spec.t()) ::
          {:ok, Nx.Tensor.t(), Transform.t()} | {:error, {:unsupported_format, term()}}
  def prepare(%Frame{format: {:raw, :I420}} = frame, %Spec{} = spec) do
    {image, transform} =
      frame
      |> colour(spec.colour)
      |> resize(frame, spec)

    {:ok, to_tensor(image, spec), transform}
  end

  def prepare(%Frame{format: format}, _spec), do: {:error, {:unsupported_format, format}}

  @doc """
  Map a box in model-input pixels to frame pixels, clipped to the frame.
  """
  @spec to_frame({number(), number(), number(), number()}, Transform.t()) ::
          {float(), float(), float(), float()}
  def to_frame({x1, y1, x2, y2}, %Transform{} = transform) do
    {frame_x(x1, transform), frame_y(y1, transform), frame_x(x2, transform),
     frame_y(y2, transform)}
  end

  defp frame_x(x, t), do: ((x - t.offset_x) * t.scale_x) |> max(0.0) |> min(t.width * 1.0)
  defp frame_y(y, t), do: ((y - t.offset_y) * t.scale_y) |> max(0.0) |> min(t.height * 1.0)

  defp layout({1, 3, height, width}) when is_integer(height) and is_integer(width),
    do: {:ok, :nchw, width, height}

  defp layout({1, height, width, 3}) when is_integer(height) and is_integer(width),
    do: {:ok, :nhwc, width, height}

  defp layout(_shape),
    do:
      {:error,
       "an image input of {1, 3, height, width} or {1, height, width, 3}, with a fixed height and width"}

  defp supported_type(type) when type in @supported_types, do: :ok

  defp supported_type(type),
    do: {:error, "an image input of type u8, s8 or f32, not #{inspect(type)}"}

  defp affine(_opts, %Quantisation{axis: axis}) when not is_nil(axis),
    do: {:error, "an image input quantised per tensor, not per axis"}

  # raw = ((pixel - mean) / std) * q_alpha + q_beta = pixel * alpha + beta
  defp affine(opts, quantisation) do
    {q_alpha, q_beta} = Quantisation.affine(quantisation)
    {m1, m2, m3} = Keyword.fetch!(opts, :mean)
    {s1, s2, s3} = Keyword.fetch!(opts, :std)

    alpha = {q_alpha / s1, q_alpha / s2, q_alpha / s3}
    beta = {q_beta - q_alpha * m1 / s1, q_beta - q_alpha * m2 / s2, q_beta - q_alpha * m3 / s3}
    {:ok, alpha, beta}
  end

  defp colour(%Frame{width: width, height: height, data: data}, colour) do
    data
    |> Evision.Mat.from_binary({:u, 8}, div(height * 3, 2), width, 1)
    |> Evision.cvtColor(colour_code(colour))
  end

  defp colour_code(:bgr), do: Constant.cv_COLOR_YUV2BGR_I420()
  defp colour_code(:rgb), do: Constant.cv_COLOR_YUV2RGB_I420()

  defp resize(image, frame, %Spec{resize: :stretch, width: width, height: height}) do
    {Evision.resize(image, {width, height}),
     %Transform{
       scale_x: frame.width / width,
       scale_y: frame.height / height,
       offset_x: 0,
       offset_y: 0,
       width: frame.width,
       height: frame.height
     }}
  end

  defp resize(image, frame, %Spec{resize: :letterbox, width: width, height: height} = spec) do
    ratio = min(width / frame.width, height / frame.height)
    resized_width = min(round(frame.width * ratio), width)
    resized_height = min(round(frame.height * ratio), height)

    {left, top} =
      letterbox_offset(spec.letterbox_align, width - resized_width, height - resized_height)

    pad = spec.pad

    padded =
      image
      |> Evision.resize({resized_width, resized_height})
      |> Evision.copyMakeBorder(
        top,
        height - resized_height - top,
        left,
        width - resized_width - left,
        Constant.cv_BORDER_CONSTANT(),
        value: {pad, pad, pad}
      )

    {padded,
     %Transform{
       scale_x: frame.width / resized_width,
       scale_y: frame.height / resized_height,
       offset_x: left,
       offset_y: top,
       width: frame.width,
       height: frame.height
     }}
  end

  defp letterbox_offset(:top_left, _spare_x, _spare_y), do: {0, 0}
  defp letterbox_offset(:centre, spare_x, spare_y), do: {div(spare_x, 2), div(spare_y, 2)}

  defp to_tensor(image, %Spec{} = spec) do
    {a1, a2, a3} = spec.alpha
    {b1, b2, b3} = spec.beta
    depth = cv_depth(spec.type)

    channels =
      image
      |> Evision.split()
      |> Enum.zip([{a1, b1}, {a2, b2}, {a3, b3}])
      |> Enum.map(fn {channel, {alpha, beta}} ->
        Evision.addWeighted(channel, alpha, channel, 0.0, beta, dtype: depth)
      end)

    case spec.layout do
      :nchw ->
        channels
        |> Enum.map(&Evision.Mat.to_binary/1)
        |> IO.iodata_to_binary()
        |> Nx.from_binary(spec.type)
        |> Nx.reshape({1, 3, spec.height, spec.width})

      :nhwc ->
        channels
        |> Evision.merge()
        |> Evision.Mat.to_binary()
        |> Nx.from_binary(spec.type)
        |> Nx.reshape({1, spec.height, spec.width, 3})
    end
  end

  defp cv_depth({:u, 8}), do: Constant.cv_8U()
  defp cv_depth({:s, 8}), do: Constant.cv_8S()
  defp cv_depth({:f, 32}), do: Constant.cv_32F()
end
