# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Estimator.ObjectDetection.LabelsTest do
  use ExUnit.Case, async: true

  alias BB.Estimator.ObjectDetection.Labels

  describe "coco80/0" do
    test "has the 80 classes, contiguously" do
      labels = Labels.coco80()
      assert length(labels) == 80
      assert labels == Enum.uniq(labels)
      refute "???" in labels
      assert Enum.at(labels, 0) == "person"
      assert Enum.at(labels, 16) == "dog"
      assert Enum.at(labels, 79) == "toothbrush"
    end
  end

  describe "coco90/0" do
    test "has COCO's ids 1 to 90 at indices 0 to 89" do
      labels = Labels.coco90()
      assert length(labels) == 90
      assert Enum.at(labels, 0) == "person"
      assert Enum.at(labels, 17) == "dog"
      assert Enum.at(labels, 89) == "toothbrush"
    end

    test "leaves COCO's ten unused ids in place" do
      unused =
        Labels.coco90()
        |> Enum.with_index(1)
        |> Enum.filter(fn {label, _id} -> label == "???" end)
        |> Enum.map(fn {_label, id} -> id end)

      assert unused == [12, 26, 29, 30, 45, 66, 68, 69, 71, 83]
    end
  end

  test "both lists name the same classes in the same order" do
    assert Enum.reject(Labels.coco90(), &(&1 == "???")) == Labels.coco80()
  end
end
