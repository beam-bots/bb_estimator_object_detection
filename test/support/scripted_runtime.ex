# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Estimator.ObjectDetection.Test.ScriptedRuntime do
  @moduledoc """
  A runtime that describes the input and outputs it is given as options,
  and answers every run with the same output values.

  Options:

  - `:input` - the input `BB.Inference.Description.Tensor`
  - `:outputs` - `{tensor, values}` pairs, `values` being a flat list

  Each run's inputs are sent to the pid stored at
  `{BB.Estimator.ObjectDetection.Test.ScriptedRuntime, :recipient}` in
  `:persistent_term`, if there is one, as `{:scripted_runtime, :run, inputs}`.
  """

  @behaviour BB.Inference.Runtime

  alias BB.Inference.Description

  @impl true
  def load(_path, opts), do: {:ok, opts}

  @impl true
  def describe(opts) do
    %Description{
      inputs: [Keyword.fetch!(opts, :input)],
      outputs: opts |> Keyword.fetch!(:outputs) |> Enum.map(&elem(&1, 0))
    }
  end

  @impl true
  def run(opts, inputs) do
    case :persistent_term.get({__MODULE__, :recipient}, nil) do
      nil -> :ok
      pid -> send(pid, {:scripted_runtime, :run, inputs})
    end

    {:ok,
     opts
     |> Keyword.fetch!(:outputs)
     |> Map.new(fn {tensor, values} ->
       {tensor.name, values |> Nx.tensor(type: tensor.type) |> Nx.reshape(tensor.shape)}
     end)}
  end

  @impl true
  def can?(_capability), do: false
end
