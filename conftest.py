"""Keep what a test or a doctest registers in :mod:`recode.formats` to itself."""

import pytest

from recode import formats


@pytest.fixture(autouse=True)
def _struct_formats_registered_in_a_test_end_with_it(monkeypatch):
    """Give each test and each doctest its own copy of the two format registries."""
    monkeypatch.setattr(formats, "_registry", dict(formats._registry))
    numpy_formats = formats._numpy_dtype_formats
    monkeypatch.setattr(
        formats,
        "_numpy_dtype_formats",
        None if numpy_formats is None else dict(numpy_formats),
    )
