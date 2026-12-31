"""An open registry of the ``struct`` format characters recode infers for Python types.

``specs_from_frames`` has to turn what it sees in the first frames (an ``int``, a
``float``, a numpy scalar...) into a :mod:`struct` format character. That table used to be
a closed, string-keyed dict. It is now a registry you can extend::

    >>> from fractions import Fraction
    >>> register_struct_format(Fraction, 'd')
    >>> struct_format_of(Fraction)
    'd'

Lookup is by type, along the type's method resolution order, so a registered base class
covers its subclasses (``bool`` is registered itself, since it is an ``int`` subclass that
should not become ``'h'``). numpy dtypes are registered when numpy is importable, and
looked up by dtype, so ``np.float32`` gives ``'f'`` and ``np.uint8`` gives ``'B'``.

:func:`widen_int_format` is the range-aware part: the format a run of Python ints needs.
"""

from __future__ import annotations

import operator
import struct
import sys
from collections.abc import Iterable, Iterator, Mapping
from decimal import InvalidOperation
from numbers import Number
from typing import Any

#: The signed formats an unconstrained Python ``int`` is widened through, narrowest first.
INT_FORMATS = ("h", "i", "q")
#: Used only when a value does not fit the signed ones but is a non-negative 64-bit int.
BIGGEST_UNSIGNED_FORMAT = "Q"

_FLOAT_FORMATS = frozenset("efd")
_WHOLE_NUMBER_FORMATS = frozenset("bBhHiIlLqQ")
_NUMBER_FORMATS = _FLOAT_FORMATS | _WHOLE_NUMBER_FORMATS | {"?"}

_BYTE_ORDER_PREFIXES = "@=<>!"

# type -> format character (types, never dtypes: numpy goes through ``_numpy_formats``)
_registry: dict[type, str] = {int: "h", float: "d", bool: "?"}

# numpy dtype.str-less key: ``np.dtype(...)`` -> format; filled on first use
_numpy_dtype_formats: dict[Any, str] | None = None
_NUMPY_FORMATS = {
    "bool": "?",
    "int8": "b",
    "uint8": "B",
    "int16": "h",
    "uint16": "H",
    "int32": "i",
    "uint32": "I",
    "int64": "q",
    "uint64": "Q",
    "float16": "e",
    "float32": "f",
    "float64": "d",
}


def _check_format(fmt: str) -> str:
    """``fmt`` if it is one ``struct`` format character (and no byte order), else ``ValueError``."""
    if not isinstance(fmt, str) or len(fmt) != 1 or fmt in _BYTE_ORDER_PREFIXES:
        raise ValueError(f"expected one struct format character, got {fmt!r}")
    try:
        struct.calcsize(fmt)
    except struct.error as e:
        raise ValueError(f"{fmt!r} is not a struct format character: {e}") from e
    return fmt


def register_struct_format(type_or_dtype: Any, fmt: str) -> None:
    """Make ``fmt`` the struct format character used for ``type_or_dtype``.

    ``type_or_dtype`` is a Python type (subclasses are covered too, unless they are
    registered themselves) or, when numpy is importable, a numpy dtype or anything
    ``numpy.dtype`` understands (``'<i2'``, ``np.int16``).

    >>> class Meters(float): ...
    >>> register_struct_format(Meters, 'f')
    >>> struct_format_of(Meters)
    'f'
    >>> register_struct_format(Meters, 'not a format')
    Traceback (most recent call last):
        ...
    ValueError: expected one struct format character, got 'not a format'
    """
    fmt = _check_format(fmt)
    if isinstance(type_or_dtype, type) and not _is_numpy_scalar_type(type_or_dtype):
        _registry[type_or_dtype] = fmt
        return
    dtypes = _numpy_formats()
    np = _numpy()
    if np is None:
        raise TypeError(
            f"{type_or_dtype!r} is not a type, and numpy is not importable to read it as a dtype"
        )
    dtypes[np.dtype(type_or_dtype)] = fmt


def _numpy():
    try:
        import numpy

        return numpy
    except ImportError:
        return None


def _is_numpy_scalar_type(t: type) -> bool:
    np = _numpy()
    return np is not None and issubclass(t, np.generic)


def _numpy_formats() -> dict[Any, str]:
    global _numpy_dtype_formats
    np = _numpy()
    if _numpy_dtype_formats is None and np is not None:
        _numpy_dtype_formats = {np.dtype(k): v for k, v in _NUMPY_FORMATS.items()}
    return _numpy_dtype_formats if _numpy_dtype_formats is not None else {}


def struct_format_of(type_or_dtype: Any) -> str:
    """The struct format character registered for a type (looked up along its MRO) or numpy dtype.

    Raises ``KeyError`` naming the type when there is none.

    >>> struct_format_of(int), struct_format_of(float), struct_format_of(bool)
    ('h', 'd', '?')
    >>> struct_format_of(str)
    Traceback (most recent call last):
        ...
    KeyError: "no struct format registered for <class 'str'>: use recode.register_struct_format"
    """
    np = _numpy()
    if np is not None:
        dtypes = _numpy_formats()
        if isinstance(type_or_dtype, np.dtype):
            if type_or_dtype in dtypes:
                return dtypes[type_or_dtype]
        elif isinstance(type_or_dtype, type) and issubclass(type_or_dtype, np.generic):
            dtype = np.dtype(type_or_dtype)
            if dtype in dtypes:
                return dtypes[dtype]
    if isinstance(type_or_dtype, type):
        for klass in type_or_dtype.__mro__:
            if klass in _registry:
                return _registry[klass]
    raise KeyError(
        f"no struct format registered for {type_or_dtype!r}: use recode.register_struct_format"
    )


class _LegacyTypeToStruct(Mapping):
    """Read-only view of the registry under the old string keys (``"<class 'int'>"``).

    >>> type_to_struct["<class 'int'>"]
    'h'
    """

    def __getitem__(self, key: str) -> str:
        for t, fmt in _registry.items():
            if str(t) == key:
                return fmt
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (str(t) for t in _registry)

    def __len__(self) -> int:
        return len(_registry)


type_to_struct = _LegacyTypeToStruct()


def widen_int_format(values: Iterable[int], *, base: str = "h") -> str:
    """The narrowest of ``'h'``, ``'i'``, ``'q'`` (then ``'Q'``) that holds every value, never narrower than ``base``.

    >>> widen_int_format([1, 2, 3])
    'h'
    >>> widen_int_format([1, 2, 100000])
    'i'
    >>> widen_int_format([-1, 2**40])
    'q'
    >>> widen_int_format([2**63])
    'Q'
    >>> widen_int_format([2**64])
    Traceback (most recent call last):
        ...
    ValueError: the int value 18446744073709551616 does not fit any struct integer format (it would need more than 64 bits)
    """
    values = list(values)
    start = INT_FORMATS.index(base) if base in INT_FORMATS else 0
    for fmt in INT_FORMATS[start:]:
        bits = struct.calcsize(fmt) * 8
        if all(-(2 ** (bits - 1)) <= v < 2 ** (bits - 1) for v in values):
            return fmt
    if all(0 <= v < 2**64 for v in values):
        return BIGGEST_UNSIGNED_FORMAT
    worst = max(values, key=abs)
    raise ValueError(
        f"the int value {worst} does not fit any struct integer format (it would need more than 64 bits)"
    )


def _plain(value: Any) -> Any:
    """The Python value of a numpy scalar (which compares by rounding), else ``value``."""
    np = sys.modules.get("numpy")
    return value.item() if np is not None and isinstance(value, np.generic) else value


def _packs(fmt: str, values: list, *, exactly: bool = False) -> bool:
    """Whether ``values`` can be packed as ``fmt`` (``exactly``: and read back equal).

    What is not a number (a registered type of the user's) may not compare to what is read
    back, so its format is trusted. Not ``'?'``, though, which takes any object.
    """
    codec = struct.Struct(fmt)
    try:
        for value in values:
            packed = codec.pack(value)
            if exactly:
                (back,) = codec.unpack(packed)
                value = _plain(value)
                same = value == back or (value != value and back != back)  # nan
                if not same and (fmt == "?" or isinstance(value, Number)):
                    return False
    except (struct.error, OverflowError, TypeError):
        return False
    return True


def _mixed_channel_error(types, reason: str = "") -> ValueError:
    # In numpy 2, np.bool_.__name__ is "bool", just like the Python type.
    numpy_bool = getattr(sys.modules.get("numpy"), "bool_", None)
    names = ", ".join("numpy.bool_" if t is numpy_bool else t.__name__ for t in types)
    message = f"no struct format holds every value of a channel that mixes {names}"
    return ValueError(f"{message} ({reason})" if reason else message)


def _column_format(values: list) -> str:
    """The format of one channel, from every value seen in it.

    The format of the first value's type, when it holds them all. Else whole numbers get
    a wider one, and a mix with floats ``'d'``. A mix that no format holds exactly is
    refused, but for a channel that starts with a ``'d'``: there, rounding is expected.

    >>> _column_format([1, 2.5]), _column_format([True, 2]), _column_format([True, False])
    ('d', 'h', '?')
    >>> _column_format([2**53 + 1, 0.5])
    Traceback (most recent call last):
        ...
    ValueError: no struct format holds every value of a channel that mixes int, float
    """
    types = dict.fromkeys(map(type, values))
    first = struct_format_of(type(values[0]))
    if set(types) == {int}:
        return widen_int_format(values, base=first)
    formats = {first}
    for t in types:
        try:
            formats.add(struct_format_of(t))
        except KeyError:
            # not a registered type, but it may convert itself (a Decimal among floats)
            try:
                if _packs(first, values, exactly=first == "?"):
                    return first
            except InvalidOperation:
                raise _mixed_channel_error(
                    types, "invalid decimal comparison"
                ) from None
            raise
    has_ints = any(issubclass(t, int) and t is not bool for t in types)
    if len(formats) == 1 and not (has_ints and first in _WHOLE_NUMBER_FORMATS):
        return first
    if first == "d" or not _NUMBER_FORMATS.issuperset(formats):
        return first
    if _packs(first, values, exactly=True):
        return first
    reason = ""
    if _FLOAT_FORMATS.isdisjoint(formats):
        # of two formats of one size, the signed one: its letter is the lower case
        widest = max(formats - {"?"}, key=lambda f: (struct.calcsize(f), f))
        if _packs(widest, values, exactly=True):
            return widest
        size = struct.calcsize(widest)
        base = next(f for f in INT_FORMATS if struct.calcsize(f) >= size)
        try:
            whole_numbers = [operator.index(_plain(v)) for v in values]
        except TypeError as error:
            raise _mixed_channel_error(types, str(error)) from None
        wider = widen_int_format(whole_numbers, base=base)
        if _packs(wider, values, exactly=True):
            return wider
        reason = "struct cannot pack all original values as integers"
    if _packs("d", values, exactly=True):  # for some numpy, bools among whole numbers
        return "d"
    raise _mixed_channel_error(types, reason)


def infer_chk_format(head: list) -> str:
    """The ``chk_format`` for the frames in ``head`` (a non-empty list of frames).

    A frame is a scalar (one channel), a sequence or array (one channel per element), or a
    dict (one channel per value). Ints are given the narrowest format that holds every
    value seen, so ``[1, 2, 100000]`` is ``'i'``, not a ``'h'`` that fails when encoding.
    Whole numbers and floats in one channel make it ``'d'``, unless the first value's
    format holds them all.

    >>> infer_chk_format([1, 2, 3]), infer_chk_format([1, 2, 100000])
    ('h', 'i')
    >>> infer_chk_format([1, 2.5])
    'd'
    >>> infer_chk_format([[1, 2.5], [3, 4.5]]), infer_chk_format([{'a': 1, 'b': 2.5}])
    ('hd', 'hd')
    >>> infer_chk_format(['a'])
    Traceback (most recent call last):
        ...
    AttributeError: Unknown data format
    """
    first = head[0]
    try:
        struct_format_of(type(first))
        columns = [head]
    except KeyError:
        if isinstance(first, Mapping):
            columns = list(zip(*(f.values() for f in head)))
        elif isinstance(first, Iterable) and not isinstance(first, (str, bytes)):
            columns = list(zip(*head))
        else:
            raise AttributeError("Unknown data format") from None
    try:
        return "".join(_column_format(list(c)) for c in columns)
    except KeyError as e:
        raise AttributeError(f"Unknown data format: {e.args[0]}") from None
