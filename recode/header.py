"""A self-describing header for the generic codec path (i2mint/recode#1).

A blob made by ``mk_codec('qhh')`` carries no hint of its ``chk_format``, so it cannot be
decoded without being told. With ``mk_codec(..., self_describing=True)`` the blob starts
with a small header that says everything the decoder needs::

    >>> from recode import mk_codec, read_header, decode_self_describing
    >>> codec = mk_codec('qhh', self_describing=True, timestamp_channel=0)
    >>> blob = codec.encode([(1000, 3, -1), (1017, 4, -2)])
    >>> decode_self_describing(blob)  # no out-of-band argument
    [(1000, 3, -1), (1017, 4, -2)]
    >>> h = read_header(blob)
    >>> h.chk_format, h.n_channels, h.timestamp_channel
    ('qhh', 3, 0)

Layout (version 1; every header field is little-endian whatever the ``chk_format``'s own
byte order, which is stored as part of the format string)::

    B   version
    B   flags            bit 0: a timestamp channel is marked
    H   n_channels
    B   len(chk_format), then the chk_format (ascii)
    H   n_names          0 (no names) or n_channels; then per name: H length + utf-8
    H   timestamp channel index, only if flag bit 0 is set

The header is additive: ``mk_codec`` without ``self_describing`` produces exactly what it
always did, and blobs of :class:`recode.MetaEncoder` (names only) are untouched.
"""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass

from recode.base import ChunkedDecoder, ChunkedEncoder, StructCodecSpecs

HEADER_VERSION = 1
#: The header versions this build reads (an unknown one is refused, naming these).
KNOWN_VERSIONS = (1,)
_FLAG_TIMESTAMP = 0b1


@dataclass(frozen=True)
class Header:
    """What a self-describing blob says about itself; ``size`` is the header's length in bytes."""

    version: int
    chk_format: str
    n_channels: int
    names: tuple[str, ...] = ()
    timestamp_channel: int | None = None
    size: int = 0

    def to_bytes(self) -> bytes:
        fmt = self.chk_format.encode("ascii")
        flags = _FLAG_TIMESTAMP if self.timestamp_channel is not None else 0
        out = [
            struct.pack("<BBHB", self.version, flags, self.n_channels, len(fmt)),
            fmt,
        ]
        out.append(struct.pack("<H", len(self.names)))
        for name in self.names:
            raw = name.encode("utf-8")
            out.append(struct.pack("<H", len(raw)) + raw)
        if self.timestamp_channel is not None:
            out.append(struct.pack("<H", self.timestamp_channel))
        return b"".join(out)


def make_header(
    chk_format: str,
    *,
    names: Sequence[str] | None = None,
    timestamp_channel: int | None = None,
) -> Header:
    """A checked :class:`Header` for ``chk_format`` (names: one per channel; the timestamp channel: an index).

    >>> make_header('qhh', names=['t', 'x', 'y'], timestamp_channel=0).n_channels
    3
    >>> make_header('qhh', names=['t'])
    Traceback (most recent call last):
        ...
    ValueError: names must be empty or one per channel: got 1 names for 3 channels
    """
    specs = StructCodecSpecs(chk_format)
    names = tuple(names or ())
    if names and len(names) != specs.n_channels:
        raise ValueError(
            f"names must be empty or one per channel: got {len(names)} names for {specs.n_channels} channels"
        )
    if timestamp_channel is not None and not 0 <= timestamp_channel < specs.n_channels:
        raise ValueError(
            f"timestamp_channel {timestamp_channel} is not one of the {specs.n_channels} channels"
        )
    header = Header(
        HEADER_VERSION, chk_format, specs.n_channels, names, timestamp_channel
    )
    return Header(**{**header.__dict__, "size": len(header.to_bytes())})


def read_header(b: bytes) -> Header:
    """Parse the header at the start of ``b``.

    >>> from recode import mk_codec
    >>> read_header(mk_codec('hh', self_describing=True).encode([(1, 2)])).chk_format
    'hh'
    >>> read_header(bytes([9, 0, 0, 0]))
    Traceback (most recent call last):
        ...
    ValueError: unknown self-describing header version 9; this recode reads versions (1,)
    """
    try:
        (version,) = struct.unpack_from("<B", b, 0)
        if version not in KNOWN_VERSIONS:
            raise ValueError(
                f"unknown self-describing header version {version}; "
                f"this recode reads versions {KNOWN_VERSIONS}"
            )
        _, flags, n_channels, fmt_len = struct.unpack_from("<BBHB", b, 0)
        pos = 5
        chk_format = b[pos : pos + fmt_len].decode("ascii")
        pos += fmt_len
        (n_names,) = struct.unpack_from("<H", b, pos)
        pos += 2
        names = []
        for _ in range(n_names):
            (n,) = struct.unpack_from("<H", b, pos)
            names.append(b[pos + 2 : pos + 2 + n].decode("utf-8"))
            pos += 2 + n
        timestamp_channel = None
        if flags & _FLAG_TIMESTAMP:
            (timestamp_channel,) = struct.unpack_from("<H", b, pos)
            pos += 2
        if pos > len(b):
            raise struct.error("a name runs past the end of the blob")
    except (struct.error, UnicodeDecodeError) as e:
        raise ValueError(
            f"not a self-describing blob: the header is truncated or corrupt ({e})"
        ) from e
    return Header(version, chk_format, n_channels, tuple(names), timestamp_channel, pos)


@dataclass
class SelfDescribingEncoder:
    """Encodes frames as a header followed by the chunks."""

    header: Header

    def __post_init__(self):
        self._specs = StructCodecSpecs(self.header.chk_format)
        self._encode = ChunkedEncoder(frame_to_chk=self._specs.frame_to_chk)
        self._prefix = self.header.to_bytes()

    def __call__(self, frames) -> bytes:
        return self._prefix + self._encode(frames)

    chk_format = property(lambda self: self.header.chk_format)
    n_channels = property(lambda self: self.header.n_channels)
    chk_size_bytes = property(lambda self: self._specs.chk_size_bytes)


def decode_self_describing(b: bytes, *, as_dicts: bool = False) -> list:
    """Decode a blob made with ``self_describing=True``, knowing nothing else about it.

    With ``as_dicts=True`` (and names in the header) each frame is a dict by name.

    >>> from recode import mk_codec
    >>> blob = mk_codec('hd', self_describing=True, names=['n', 'v']).encode([(1, 2.5)])
    >>> decode_self_describing(blob), decode_self_describing(blob, as_dicts=True)
    ([(1, 2.5)], [{'n': 1, 'v': 2.5}])
    """
    header = read_header(b)
    body = b[header.size :]
    if not body:
        return []
    frames = ChunkedDecoder(
        chk_to_frame=StructCodecSpecs(header.chk_format).chk_to_frame
    )(body)
    if as_dicts:
        if not header.names:
            raise ValueError(
                "as_dicts=True needs names in the header (pass names= when encoding)"
            )
        names = header.names
        return [dict(zip(names, f if isinstance(f, tuple) else (f,))) for f in frames]
    return frames


@dataclass
class SelfDescribingDecoder:
    """Callable form of :func:`decode_self_describing`, carrying the codec's expected format.

    It decodes whatever header it finds; ``chk_format`` is only what the codec that made
    it would write.
    """

    chk_format: str = None
    n_channels: int = None
    chk_size_bytes: int = None

    def __call__(self, b: bytes, *, as_dicts: bool = False):
        return decode_self_describing(b, as_dicts=as_dicts)
