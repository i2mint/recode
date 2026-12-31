"""The struct-format registry and range-aware inference of ``specs_from_frames`` (i2mint/recode#1)."""

import struct
from decimal import Decimal
from fractions import Fraction

import pytest

import recode
from recode import (
    ChunkedDecoder,
    ChunkedEncoder,
    mk_codec,
    register_struct_format,
    specs_from_frames,
    struct_format_of,
)
from recode.formats import type_to_struct, widen_int_format
from recode.util import get_struct

try:
    import numpy as np
except ImportError:  # the numpy cases skip; the rest run without it
    np = None

needs_numpy = pytest.mark.skipif(np is None, reason="numpy is not installed")


def _round_trip(frames):
    frames, specs = specs_from_frames(frames)
    b = ChunkedEncoder(frame_to_chk=specs.frame_to_chk)(frames)
    return specs.chk_format, list(ChunkedDecoder(chk_to_frame=specs.chk_to_frame)(b))


def test_an_int_too_big_for_h_widens_instead_of_failing_at_encode():
    fmt, out = _round_trip([1, 2, 100000])
    assert fmt == "i" and out == [1, 2, 100000]


def test_a_widening_that_h_cannot_give_goes_through_q_and_big_unsigned():
    assert widen_int_format([2**40]) == "q"
    assert widen_int_format([2**63]) == "Q"
    with pytest.raises(ValueError, match=str(2**64)):
        widen_int_format([2**64])


def test_ints_that_fit_h_stay_h_and_the_widening_is_per_channel():
    assert specs_from_frames([1, -2, 32767])[1].chk_format == "h"
    fmt, out = _round_trip([(1, 5.5, 70000), (2, 6.5, -3)])
    assert fmt == "hdi" and out == [(1, 5.5, 70000), (2, 6.5, -3)]
    assert specs_from_frames([{"a": 1, "b": 2**33}])[1].chk_format == "hq"


def test_an_iterator_is_read_up_to_peek_frames_and_not_consumed():
    frames, specs = specs_from_frames(iter([1, 2, 100000]), peek=3)
    assert specs.chk_format == "i" and list(frames) == [1, 2, 100000]
    _, specs = specs_from_frames(iter([1, 2, 100000]), peek=2)
    assert (
        specs.chk_format == "h"
    )  # a documented limit: what is past the peek is not seen


@needs_numpy
def test_a_float32_array_infers_f_and_round_trips():
    arr = np.array([1.0, 2.0, 3.0], dtype="float32")
    fmt, out = _round_trip(arr)
    assert fmt == "f" and out == [1.0, 2.0, 3.0]


@needs_numpy
@pytest.mark.parametrize(
    "dtype, fmt",
    [
        ("int8", "b"),
        ("uint8", "B"),
        ("int16", "h"),
        ("uint16", "H"),
        ("int32", "i"),
        ("uint32", "I"),
        ("int64", "q"),
        ("uint64", "Q"),
        ("float64", "d"),
        ("float16", "e"),
    ],
)
def test_numpy_dtypes_infer_their_own_format(dtype, fmt):
    assert specs_from_frames(np.array([1, 2, 3], dtype=dtype))[1].chk_format == fmt


@needs_numpy
def test_a_2d_array_gives_one_channel_per_column():
    arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
    fmt, out = _round_trip(arr)
    assert fmt == "ff" and [tuple(r) for r in out] == [(1.0, 2.0), (3.0, 4.0)]


@pytest.mark.parametrize("fmt", ["B", "H", "I"])
def test_unsigned_formats_round_trip(fmt):
    top = {"B": 255, "H": 65535, "I": 2**32 - 1}[fmt]
    encode, decode = mk_codec(fmt)
    assert decode(encode([0, 1, top])) == [0, 1, top]
    with pytest.raises(struct.error):
        encode([-1])


@needs_numpy
def test_unsigned_numpy_data_round_trips_through_inference():
    fmt, out = _round_trip(np.array([0, 1, 255], dtype="uint8"))
    assert fmt == "B" and out == [0, 1, 255]


def test_a_registered_custom_type_is_used_and_subclasses_follow():
    class Meters(Fraction):
        pass

    with pytest.raises(KeyError, match="register_struct_format"):
        struct_format_of(Meters)
    register_struct_format(Fraction, "d")
    assert struct_format_of(Fraction) == "d" and struct_format_of(Meters) == "d"
    assert specs_from_frames([Meters(1, 2)])[1].chk_format == "d"


@pytest.mark.parametrize("nth", [1, 2])
def test_a_registration_ends_with_its_test(nth):
    with pytest.raises(KeyError):
        struct_format_of(Fraction)
    register_struct_format(Fraction, "d")
    if np is not None:
        assert struct_format_of(np.float16) == "e"
        register_struct_format(np.dtype("float16"), "f")


@needs_numpy
def test_a_registered_numpy_dtype_overrides_and_bad_formats_are_refused():
    register_struct_format(np.dtype("float16"), "f")
    try:
        assert struct_format_of(np.float16) == "f"
    finally:
        register_struct_format(np.dtype("float16"), "e")
    for bad in ["", "dd", "<h", "z", 3]:
        with pytest.raises(ValueError):
            register_struct_format(Fraction, bad)


def test_bool_is_its_own_format_not_an_int_one():
    assert struct_format_of(bool) == "?"


def test_boolean_without_an_integer_index_names_both_types():
    class Flag:
        def __bool__(self):
            return True

    register_struct_format(Flag, "?")
    with pytest.raises(ValueError, match="Flag, int"):
        specs_from_frames([Flag(), 2])


@needs_numpy
def test_numpy_bool_and_an_integer_that_would_round_as_a_double():
    flag = np.bool_(True)
    frames = [flag, 2**53 + 1]
    try:
        struct.pack("q", flag)
    except struct.error:
        with pytest.raises(ValueError, match=r"numpy\.bool_, int.*integer"):
            specs_from_frames(frames)
    else:  # Some versions of numpy still allow packing bools as integers.
        assert _round_trip(frames) == ("q", [1, 2**53 + 1])


def test_signaling_nan_among_bools_names_both_types():
    with pytest.raises(ValueError, match="bool, Decimal"):
        specs_from_frames([True, Decimal("sNaN")])


def test_the_old_names_still_work():
    assert (
        type_to_struct["<class 'int'>"] == "h"
        and type_to_struct["<class 'float'>"] == "d"
    )
    assert get_struct(int) == "h" and get_struct("<class 'float'>") == "d"
    assert recode.get_struct(float) == "d"
    with pytest.raises(TypeError):
        type_to_struct["<class 'int'>"] = "i"


def test_an_unknown_type_still_raises_attribute_error():
    with pytest.raises(AttributeError, match="Unknown data format"):
        specs_from_frames(["a", "b"])
