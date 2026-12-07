"""The self-describing header (i2mint/recode#1, second build item)."""

import struct

import pytest

from recode import (
    MetaDecoder,
    MetaEncoder,
    StructCodecSpecs,
    decode_self_describing,
    frame_to_meta,
    meta_to_frame,
    mk_codec,
    read_header,
)
from recode.header import KNOWN_VERSIONS

TIMESERIES = [(1000, 3, -1), (1017, 4, -2)]


def test_a_blob_decodes_with_no_out_of_band_argument():
    blob = mk_codec("qhh", self_describing=True, timestamp_channel=0).encode(TIMESERIES)
    assert decode_self_describing(blob) == TIMESERIES  # nothing but the bytes
    h = read_header(blob)
    assert (h.chk_format, h.n_channels, h.timestamp_channel, h.names) == (
        "qhh",
        3,
        0,
        (),
    )


def test_the_codec_s_own_decode_round_trips():
    codec = mk_codec("qhh", self_describing=True, timestamp_channel=0)
    assert codec.decode(codec.encode(TIMESERIES)) == TIMESERIES
    assert (
        codec.encode.chk_format,
        codec.encode.n_channels,
        codec.encode.chk_size_bytes,
    ) == ("qhh", 3, 12)


def test_the_body_is_exactly_the_plain_codec_output_and_the_default_is_unchanged():
    plain = mk_codec("qhh")
    assert plain.encode(TIMESERIES) == struct.pack("qhh", 1000, 3, -1) + struct.pack(
        "qhh", 1017, 4, -2
    )
    blob = mk_codec("qhh", self_describing=True).encode(TIMESERIES)
    assert blob.endswith(plain.encode(TIMESERIES)) and len(blob) > len(
        plain.encode(TIMESERIES)
    )


def test_names_and_the_dict_form():
    codec = mk_codec(
        "qhh", self_describing=True, names=["t", "x", "é"], timestamp_channel=0
    )
    blob = codec.encode(TIMESERIES)
    assert read_header(blob).names == ("t", "x", "é")
    assert decode_self_describing(blob, as_dicts=True)[1] == {
        "t": 1017,
        "x": 4,
        "é": -2,
    }


def test_a_byte_order_prefix_and_a_single_channel_survive():
    blob = mk_codec(">h", self_describing=True).encode([1, 2, 3])
    assert read_header(blob).chk_format == ">h" and decode_self_describing(blob) == [
        1,
        2,
        3,
    ]


def test_an_empty_stream_is_a_header_only_blob():
    blob = mk_codec("hh", self_describing=True).encode([])
    assert decode_self_describing(blob) == [] and read_header(blob).size == len(blob)


def test_an_unknown_version_is_refused_naming_the_known_ones():
    blob = bytearray(mk_codec("h", self_describing=True).encode([1]))
    blob[0] = 7
    with pytest.raises(ValueError, match=rf"version 7.*{KNOWN_VERSIONS}"):
        decode_self_describing(bytes(blob))


def test_a_truncated_header_is_refused():
    blob = mk_codec("hh", self_describing=True, names=["a", "b"]).encode([(1, 2)])
    with pytest.raises(ValueError, match="truncated or corrupt"):
        read_header(blob[:7])


def test_a_header_cut_inside_a_name_is_refused_not_misread():
    blob = mk_codec("hh", self_describing=True, names=["alpha", "beta"]).encode([])
    with pytest.raises(ValueError, match="truncated or corrupt"):
        read_header(blob[:-3])


@pytest.mark.parametrize(
    "kw",
    [
        {"names": ["only one"]},
        {"timestamp_channel": 5},
        {"timestamp_channel": -1},
    ],
)
def test_bad_names_or_timestamp_channel_are_refused_at_construction(kw):
    with pytest.raises(ValueError):
        mk_codec("hh", self_describing=True, **kw)


def test_names_without_the_header_are_refused_not_dropped():
    with pytest.raises(ValueError, match="self_describing"):
        mk_codec("hh", names=["a", "b"])


def test_as_dicts_without_names_says_so():
    blob = mk_codec("hh", self_describing=True).encode([(1, 2)])
    with pytest.raises(ValueError, match="names"):
        decode_self_describing(blob, as_dicts=True)


def test_an_old_names_only_blob_decodes_unchanged():
    data = [{"foo": 1.1, "bar": 2.2}, {"foo": 3.3, "bar": 4.4}]
    specs = StructCodecSpecs("dd")
    blob = MetaEncoder(frame_to_chk=specs.frame_to_chk, frame_to_meta=frame_to_meta)(
        data
    )
    assert blob[:2] == b"\x07\x00"  # the old layout: length, then the joined names
    assert (
        MetaDecoder(chk_to_frame=specs.chk_to_frame, meta_to_frame=meta_to_frame)(blob)
        == data
    )
