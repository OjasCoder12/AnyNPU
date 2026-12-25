"""Input generation/parsing, output summaries and parity comparisons."""

from __future__ import annotations

import numpy as np
import pytest

from anynpu.errors import ModelError
from anynpu.feeds import (
    build_feeds,
    build_feeds_from_values,
    compare_outputs,
    describe_inputs,
    describe_outputs,
    dtype_for_onnx,
    load_value,
    make_random_feeds,
    resolved_shape,
    summarize_outputs,
)

from conftest import FakeMeta


class MiniSession:
    def __init__(self, inputs, outputs=None):
        self._inputs = inputs
        self._outputs = outputs or [FakeMeta("out", ["N", 2], "tensor(float)")]

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs


# -- dtype / shape -----------------------------------------------------------


@pytest.mark.parametrize(
    "type_str, dtype",
    [
        ("tensor(float)", np.float32),
        ("tensor(double)", np.float64),
        ("tensor(int64)", np.int64),
        ("tensor(int32)", np.int32),
        ("tensor(uint8)", np.uint8),
        ("tensor(bool)", np.bool_),
    ],
)
def test_dtype_for_onnx(type_str, dtype):
    assert dtype_for_onnx(type_str) == dtype


def test_dtype_for_unknown_onnx_type_raises():
    with pytest.raises(ModelError):
        dtype_for_onnx("sequence(map(int64))")


def test_dynamic_shape_resolution_uses_batch_size_for_first_dim():
    assert resolved_shape(["batch", 8], batch_size=4) == (4, 8)
    assert resolved_shape([None, "seq"], batch_size=None) == (1, 1)
    assert resolved_shape([2, 3], batch_size=99) == (2, 3)


# -- random feeds ------------------------------------------------------------


def test_make_random_feeds_types_and_shapes():
    session = MiniSession(
        [
            FakeMeta("x", ["batch", 3], "tensor(float)"),
            FakeMeta("ids", [2, "n"], "tensor(int64)"),
            FakeMeta("mask", [2, 2], "tensor(bool)"),
            FakeMeta("name", [1], "tensor(string)"),
        ]
    )
    feeds = make_random_feeds(session, seed=1, batch_size=5)
    assert feeds["x"].shape == (5, 3) and feeds["x"].dtype == np.float32
    assert feeds["ids"].shape == (2, 1) and feeds["ids"].dtype == np.int64
    assert feeds["mask"].shape == (2, 2) and feeds["mask"].dtype == np.bool_
    assert feeds["name"].dtype == object
    # Deterministic for a given seed.
    again = make_random_feeds(session, seed=1, batch_size=5)
    np.testing.assert_array_equal(feeds["x"], again["x"])
    np.testing.assert_array_equal(feeds["ids"], again["ids"])


# -- parsing input values ----------------------------------------------------


def test_load_value_inline_json_and_commas():
    arr = load_value("[[1, 2, 3, 4]]", np.float32, "x")
    assert arr.shape == (1, 4)
    assert arr.dtype == np.float32
    flat = load_value("1,2,3,4", np.int64, "x")
    np.testing.assert_array_equal(flat, np.array([1, 2, 3, 4], dtype=np.int64))


def test_load_value_from_npy_and_json_files(tmp_path):
    npy = tmp_path / "x.npy"
    np.save(npy, np.arange(8, dtype=np.float32).reshape(1, 8))
    arr = load_value("@" + str(npy), np.float32, "input")
    assert arr.shape == (1, 8)
    arr2 = load_value(str(npy), np.float64, "input")
    assert arr2.dtype == np.float64

    js = tmp_path / "x.json"
    js.write_text("[[1, 2, 3, 4]]")
    arr3 = load_value("@" + str(js), np.float32, "x")
    assert arr3.shape == (1, 4)

    csv = tmp_path / "x.csv"
    csv.write_text("1,2\n3,4\n")
    arr4 = load_value("@" + str(csv), np.int32, "x")
    assert arr4.shape == (2, 2)


def test_load_value_missing_file_raises():
    with pytest.raises(ModelError):
        load_value("@/definitely/not/here.npy", np.float32, "x")


def test_load_value_unparseable_raises():
    with pytest.raises(ModelError):
        load_value("not a tensor !!!", np.float32, "x")


def test_build_feeds_from_values_and_random_fill():
    metas = [
        FakeMeta("x", [1, 4], "tensor(float)"),
        FakeMeta("bias", [1, 4], "tensor(float)"),
    ]
    session = MiniSession(metas)
    feeds, random_names = build_feeds_from_values(session, {"x": [[1, 2, 3, 4]]})
    assert random_names == ["bias"]
    assert feeds["x"].dtype == np.float32
    np.testing.assert_array_equal(feeds["x"], np.array([[1, 2, 3, 4]], dtype=np.float32))
    assert feeds["bias"].shape == (1, 4)

    with pytest.raises(ModelError) as info:
        build_feeds_from_values(session, {"nope": [[1, 2, 3, 4]]})
    assert "Unknown input" in str(info.value)
    with pytest.raises(ModelError) as info:
        build_feeds_from_values(session, {"x": [[1, 2, 3]]})
    assert "expects shape" in str(info.value)
    with pytest.raises(ModelError):
        build_feeds_from_values(session, {}, fill_random=False)
    with pytest.raises(ModelError):
        build_feeds_from_values(session, {"x": ["not", "numbers", "at", "all", "here"]})


def test_build_feeds_from_values_all_random():
    session = MiniSession([FakeMeta("x", ["N", 2], "tensor(float)")])
    feeds, random_names = build_feeds_from_values(session, None, batch_size=3, seed=1)
    assert random_names == ["x"]
    assert feeds["x"].shape == (3, 2)


def test_build_feeds_mixes_explicit_and_random_inputs():
    metas = [
        FakeMeta("input", [1, 8], "tensor(float)"),
        FakeMeta("bias", [1, 8], "tensor(float)"),
    ]
    session = MiniSession(metas)
    feeds, random_names = build_feeds(session, ["input=[[1,2,3,4,5,6,7,8]]"], seed=0)
    assert feeds["input"][0, 0] == 1.0
    assert random_names == ["bias"]
    assert feeds["bias"].shape == (1, 8)


def test_build_feeds_all_random_when_no_args():
    session = MiniSession([FakeMeta("input", [1, 8], "tensor(float)")])
    feeds, random_names = build_feeds(session, [])
    assert random_names == ["input"]
    assert feeds["input"].shape == (1, 8)


def test_build_feeds_single_input_shorthand():
    session = MiniSession([FakeMeta("input", [1, 4], "tensor(float)")])
    feeds, random_names = build_feeds(session, ["[[1,2,3,4]]"])
    assert random_names == []
    np.testing.assert_array_equal(feeds["input"], np.array([[1, 2, 3, 4]], dtype=np.float32))


def test_build_feeds_unknown_name_and_bad_shape():
    session = MiniSession([FakeMeta("input", [1, 4], "tensor(float)")])
    with pytest.raises(ModelError) as info:
        build_feeds(session, ["other=[[1,2,3,4]]"])
    assert "Unknown input" in str(info.value)
    with pytest.raises(ModelError) as info:
        build_feeds(session, ["input=[[1,2,3]]"])
    assert "expects shape" in str(info.value)


def test_build_feeds_requires_all_when_random_disabled():
    session = MiniSession([FakeMeta("input", [1, 4], "tensor(float)")])
    with pytest.raises(ModelError):
        build_feeds(session, [], fill_random=False)


# -- output comparison and summaries ---------------------------------------


def test_compare_outputs_exact_and_within_tolerance():
    ref = [np.array([[1.0, 2.0]], dtype=np.float32)]
    same = compare_outputs([np.array([[1.0, 2.0]], dtype=np.float32)], ref)
    assert same.ok and same.max_abs_diff == 0.0
    close = compare_outputs([np.array([[1.001, 2.0]], dtype=np.float32)], ref, atol=1e-2, rtol=1e-2)
    assert close.ok and close.max_abs_diff == pytest.approx(0.001, abs=1e-6)


def test_compare_outputs_detects_failure_gave_up_tolerance():
    ref = [np.array([[1.0, 2.0]], dtype=np.float32)]
    far = compare_outputs([np.array([[1.5, 2.0]], dtype=np.float32)], ref, atol=1e-2, rtol=1e-2)
    assert not far.ok
    assert far.max_abs_diff == pytest.approx(0.5)
    assert "differs beyond tolerance" in far.detail


def test_compare_outputs_shape_count_and_dtype_casting():
    ref = [np.array([[1.0, 2.0]], dtype=np.float32)]
    wrong_shape = compare_outputs([np.array([[1.0, 2.0, 3.0]], dtype=np.float32)], ref)
    assert not wrong_shape.ok and "shape" in wrong_shape.detail
    wrong_count = compare_outputs([], ref)
    assert not wrong_count.ok and "count" in wrong_count.detail
    # float16 vs float32 comparisons should cast safely.
    fp16 = compare_outputs([np.array([[1.0, 2.0]], dtype=np.float16)], ref)
    assert fp16.ok
    # NaN equals NaN when both sides have it.
    nan_ref = [np.array([[np.nan, 1.0]], dtype=np.float32)]
    nan_got = [np.array([[np.nan, 1.0]], dtype=np.float32)]
    assert compare_outputs(nan_got, nan_ref).ok


def test_summarize_outputs_contains_stats_and_preview():
    class OutSession:
        def get_outputs(self):
            return [FakeMeta("logits", [1, 4], "tensor(float)")]

    outputs = [np.array([[1.0, -2.0, 3.0, 4.0]], dtype=np.float32)]
    summary = summarize_outputs(outputs, OutSession())
    assert summary[0]["name"] == "logits"
    assert summary[0]["shape"] == [1, 4]
    assert summary[0]["min"] == -2.0
    assert summary[0]["max"] == 4.0
    assert summary[0]["preview"] == [1.0, -2.0, 3.0, 4.0]


def test_describe_inputs_and_outputs():
    session = MiniSession([FakeMeta("x", [1, 8], "tensor(float)")])
    assert describe_inputs(session) == [{"name": "x", "shape": [1, 8], "type": "tensor(float)"}]
    assert describe_outputs(session) == [{"name": "out", "shape": ["N", 2], "type": "tensor(float)"}]
