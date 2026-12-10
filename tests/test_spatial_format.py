import numpy as np
import pytest

from waveleet.format import (
    decode_coefficients,
    encode_coefficients,
)
from waveleet.spatial import dwt_2d, haar_2d, inverse_dwt_2d, inverse_haar_2d


@pytest.mark.parametrize("shape", [(8, 8), (9, 7), (1, 1)])
def test_haar_round_trip(shape):
    rng = np.random.default_rng(42)
    image = rng.random(shape)

    coefficients = haar_2d(image, levels=2)
    restored = inverse_haar_2d(coefficients, levels=2, shape=shape)

    np.testing.assert_allclose(restored, image, atol=1e-10)


@pytest.mark.parametrize("shape", [(8, 8), (9, 7), (16, 10)])
def test_53_round_trip(shape):
    rng = np.random.default_rng(7)
    image = rng.random(shape)

    coefficients = dwt_2d(image, levels=2, wavelet="5/3")
    restored = inverse_dwt_2d(
        coefficients,
        levels=2,
        wavelet="5/3",
        shape=shape,
    )

    np.testing.assert_allclose(restored, image, atol=1e-7)


def test_format_round_trip():
    coefficients = np.arange(35, dtype=np.float32).reshape(5, 7)

    encoded = encode_coefficients(coefficients, levels=2, transform="5/3")
    header, decoded = decode_coefficients(encoded)

    assert header.width == 7
    assert header.height == 5
    assert header.levels == 2
    assert header.transform == "cdf5"
    np.testing.assert_allclose(decoded, coefficients)


def test_format_rejects_bad_magic():
    coefficients = np.ones((4, 4), dtype=np.float32)

    with pytest.raises(ValueError, match="Invalid"):
        decode_coefficients(b"NOPE" + encode_coefficients(coefficients)[4:])


def test_format_rejects_truncated_header():
    with pytest.raises(ValueError, match="Truncated"):
        decode_coefficients(b"WLET" + b"\x00" * 8)
