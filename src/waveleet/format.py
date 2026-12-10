"""Compatibility imports for bitstream serialization."""

from waveleet.core.format import (
    MAGIC,
    VERSION,
    BitstreamHeader,
    decode_coefficients,
    deserialize_coefficients,
    encode_coefficients,
    serialize_coefficients,
)

__all__ = [
    "MAGIC",
    "VERSION",
    "BitstreamHeader",
    "decode_coefficients",
    "deserialize_coefficients",
    "encode_coefficients",
    "serialize_coefficients",
]
