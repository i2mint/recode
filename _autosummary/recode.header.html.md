# recode.header

A self-describing header for the generic codec path (i2mint/recode#1).

A blob made by `mk_codec('qhh')` carries no hint of its `chk_format`, so it cannot be
decoded without being told. With `mk_codec(..., self_describing=True)` the blob starts
with a small header that says everything the decoder needs:

```default
>>> from recode import mk_codec, read_header, decode_self_describing
>>> codec = mk_codec('qhh', self_describing=True, timestamp_channel=0)
>>> blob = codec.encode([(1000, 3, -1), (1017, 4, -2)])
>>> decode_self_describing(blob)  # no out-of-band argument
[(1000, 3, -1), (1017, 4, -2)]
>>> h = read_header(blob)
>>> h.chk_format, h.n_channels, h.timestamp_channel
('qhh', 3, 0)
```

Layout (version 1; every header field is little-endian whatever the `chk_format`’s own
byte order, which is stored as part of the format string):

```default
B   version
B   flags            bit 0: a timestamp channel is marked
H   n_channels
B   len(chk_format), then the chk_format (ascii)
H   n_names          0 (no names) or n_channels; then per name: H length + utf-8
H   timestamp channel index, only if flag bit 0 is set
```

The header is additive: `mk_codec` without `self_describing` produces exactly what it
always did, and blobs of `recode.MetaEncoder` (names only) are untouched.

### Module Attributes

| [`KNOWN_VERSIONS`](#recode.header.KNOWN_VERSIONS)   | The header versions this build reads (an unknown one is refused, naming these).   |
|-------------------------------------------------------------------|-----------------------------------------------------------------------------------|

### Functions

| [`decode_self_describing`](#recode.header.decode_self_describing)(b, \*[, as_dicts])   | Decode a blob made with `self_describing=True`, knowing nothing else about it.                                                                |
|----------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------|
| [`make_header`](#recode.header.make_header)(chk_format, \*[, names, ...])   | A checked [`Header`](#recode.header.Header) for `chk_format` (names: one per channel; the timestamp channel: an index). |
| [`read_header`](#recode.header.read_header)(b)                              | Parse the header at the start of `b`.                                                                                                         |

### Classes

| [`Header`](#recode.header.Header)(version, chk_format, n_channels[, ...])   | What a self-describing blob says about itself; `size` is the header's length in bytes.                                            |
|---------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------|
| [`SelfDescribingDecoder`](#recode.header.SelfDescribingDecoder)([chk_format, ...])         | Callable form of [`decode_self_describing()`](#recode.header.decode_self_describing), carrying the codec's expected format. |
| [`SelfDescribingEncoder`](#recode.header.SelfDescribingEncoder)(header)                    | Encodes frames as a header followed by the chunks.                                                                                |

### *class* recode.header.Header(version, chk_format, n_channels, names=(), timestamp_channel=None, size=0)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

What a self-describing blob says about itself; `size` is the header’s length in bytes.

### recode.header.KNOWN_VERSIONS *= (1,)*

The header versions this build reads (an unknown one is refused, naming these).

### *class* recode.header.SelfDescribingDecoder(chk_format=None, n_channels=None, chk_size_bytes=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Callable form of [`decode_self_describing()`](#recode.header.decode_self_describing), carrying the codec’s expected format.

It decodes whatever header it finds; `chk_format` is only what the codec that made
it would write.

### *class* recode.header.SelfDescribingEncoder(header)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Encodes frames as a header followed by the chunks.

### recode.header.decode_self_describing(b, `*`, as_dicts=False)

Decode a blob made with `self_describing=True`, knowing nothing else about it.

With `as_dicts=True` (and names in the header) each frame is a dict by name.

```pycon
>>> from recode import mk_codec
>>> blob = mk_codec('hd', self_describing=True, names=['n', 'v']).encode([(1, 2.5)])
>>> decode_self_describing(blob), decode_self_describing(blob, as_dicts=True)
([(1, 2.5)], [{'n': 1, 'v': 2.5}])
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)

### recode.header.make_header(chk_format, `*`, names=None, timestamp_channel=None)

A checked [`Header`](#recode.header.Header) for `chk_format` (names: one per channel; the timestamp channel: an index).

```pycon
>>> make_header('qhh', names=['t', 'x', 'y'], timestamp_channel=0).n_channels
3
>>> make_header('qhh', names=['t'])
Traceback (most recent call last):
    ...
ValueError: names must be empty or one per channel: got 1 names for 3 channels
```

* **Return type:**
  [`Header`](#recode.header.Header)

### recode.header.read_header(b)

Parse the header at the start of `b`.

```pycon
>>> from recode import mk_codec
>>> read_header(mk_codec('hh', self_describing=True).encode([(1, 2)])).chk_format
'hh'
>>> read_header(bytes([9, 0, 0, 0]))
Traceback (most recent call last):
    ...
ValueError: unknown self-describing header version 9; this recode reads versions (1,)
```

* **Return type:**
  [`Header`](#recode.header.Header)
