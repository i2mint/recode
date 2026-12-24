# recode.formats

An open registry of the `struct` format characters recode infers for Python types.

`specs_from_frames` has to turn what it sees in the first frames (an `int`, a
`float`, a numpy scalar…) into a [`struct`](https://docs.python.org/3/library/struct.html#module-struct) format character. That table used to be
a closed, string-keyed dict. It is now a registry you can extend:

```default
>>> from fractions import Fraction
>>> register_struct_format(Fraction, 'd')
>>> struct_format_of(Fraction)
'd'
```

Lookup is by type, along the type’s method resolution order, so a registered base class
covers its subclasses (`bool` is registered itself, since it is an `int` subclass that
should not become `'h'`). numpy dtypes are registered when numpy is importable, and
looked up by dtype, so `np.float32` gives `'f'` and `np.uint8` gives `'B'`.

[`widen_int_format()`](#recode.formats.widen_int_format) is the range-aware part: the format a run of Python ints needs.

### Module Attributes

| [`INT_FORMATS`](#recode.formats.INT_FORMATS)             | The signed formats an unconstrained Python `int` is widened through, narrowest first.   |
|--------------------------------------------------------------------------|-----------------------------------------------------------------------------------------|
| [`BIGGEST_UNSIGNED_FORMAT`](#recode.formats.BIGGEST_UNSIGNED_FORMAT) | Used only when a value does not fit the signed ones but is a non-negative 64-bit int.   |

### Functions

| [`infer_chk_format`](#recode.formats.infer_chk_format)(head)                     | The `chk_format` for the frames in `head` (a non-empty list of frames).                               |
|---------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------|
| [`register_struct_format`](#recode.formats.register_struct_format)(type_or_dtype, fmt) | Make `fmt` the struct format character used for `type_or_dtype`.                                      |
| [`struct_format_of`](#recode.formats.struct_format_of)(type_or_dtype)            | The struct format character registered for a type (looked up along its MRO) or numpy dtype.           |
| [`widen_int_format`](#recode.formats.widen_int_format)(values, \*[, base])       | The narrowest of `'h'`, `'i'`, `'q'` (then `'Q'`) that holds every value, never narrower than `base`. |

### recode.formats.BIGGEST_UNSIGNED_FORMAT *= 'Q'*

Used only when a value does not fit the signed ones but is a non-negative 64-bit int.

### recode.formats.INT_FORMATS *= ('h', 'i', 'q')*

The signed formats an unconstrained Python `int` is widened through, narrowest first.

### recode.formats.infer_chk_format(head)

The `chk_format` for the frames in `head` (a non-empty list of frames).

A frame is a scalar (one channel), a sequence or array (one channel per element), or a
dict (one channel per value). Ints are given the narrowest format that holds every
value seen, so `[1, 2, 100000]` is `'i'`, not a `'h'` that fails when encoding.
Whole numbers and floats in one channel make it `'d'`, unless the first value’s
format holds them all.

```pycon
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
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### recode.formats.register_struct_format(type_or_dtype, fmt)

Make `fmt` the struct format character used for `type_or_dtype`.

`type_or_dtype` is a Python type (subclasses are covered too, unless they are
registered themselves) or, when numpy is importable, a numpy dtype or anything
`numpy.dtype` understands (`'<i2'`, `np.int16`).

```pycon
>>> class Meters(float): ...
>>> register_struct_format(Meters, 'f')
>>> struct_format_of(Meters)
'f'
>>> register_struct_format(Meters, 'not a format')
Traceback (most recent call last):
    ...
ValueError: expected one struct format character, got 'not a format'
```

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### recode.formats.struct_format_of(type_or_dtype)

The struct format character registered for a type (looked up along its MRO) or numpy dtype.

Raises `KeyError` naming the type when there is none.

```pycon
>>> struct_format_of(int), struct_format_of(float), struct_format_of(bool)
('h', 'd', '?')
>>> struct_format_of(str)
Traceback (most recent call last):
    ...
KeyError: "no struct format registered for <class 'str'>: use recode.register_struct_format"
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### recode.formats.widen_int_format(values, `*`, base='h')

The narrowest of `'h'`, `'i'`, `'q'` (then `'Q'`) that holds every value, never narrower than `base`.

```pycon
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
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)
