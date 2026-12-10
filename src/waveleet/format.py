"""Waveleet bitstream header and coefficient serialization."""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

MAGIC = b"WLET"
VERSION = 1
_HEADER = struct.Struct(">4sHIIII4s")


@dataclass(frozen=True)
class BitstreamHeader:
    """Fixed header for one serialized coefficient frame."""

    width: int
    height: int
    levels: int
    payload_length: int
    transform: str = "5/3"

    def __post_init__(self) -> None:
        if self.width < 1 or self.height < 1:
            raise ValueError("width and height must be positive.")
        if self.levels < 1:
            raise ValueError("levels must be positive.")
        if self.payload_length < 1:
            raise ValueError("payload_length must be positive.")

    def to_bytes(self) -> bytes:
        transform = self.transform.encode("ascii")
        if len(transform) != 4:
            raise ValueError("transform name must encode to exactly 4 ASCII bytes.")
        return _HEADER.pack(
            MAGIC,
            VERSION,
            self.width,
            self.height,
            self.levels,
            self.payload_length,
            transform,
        )

    @classmethod
    def from_bytes(cls, data: bytes | bytearray | memoryview) -> BitstreamHeader:
        raw = bytes(data)
        if len(raw) < _HEADER.size:
            raise ValueError("Truncated Waveleet header.")
        magic, version, width, height, levels, payload_length, transform = (
            _HEADER.unpack(raw[: _HEADER.size])
        )
        if magic != MAGIC:
            raise ValueError("Invalid Waveleet magic.")
        if version != VERSION:
            raise ValueError(f"Unsupported Waveleet format version: {version}.")
        transform_name = transform.decode("ascii").rstrip("\x00")
        return cls(
            width=width,
            height=height,
            levels=levels,
            payload_length=payload_length,
            transform=transform_name,
        )


def encode_coefficients(
    coefficients: ArrayLike,
    *,
    levels: int = 1,
    transform: str = "5/3",
) -> bytes:
    """Serialize a 2D float coefficient frame as a fixed Waveleet header plus float32 payload."""
    array = np.asarray(coefficients)
    if array.ndim != 2:
        raise ValueError("Coefficients must be a 2D array.")
    if levels < 1:
        raise ValueError("levels must be positive.")

    normalized_transform = {
        "5/3": "cdf5",
        "cdf53": "cdf5",
        "le-gall": "cdf5",
        "legall": "cdf5",
        "haar": "haar",
    }.get(transform.lower())
    if normalized_transform is None:
        raise ValueError("Unsupported transform. Use 'haar' or '5/3'.")

    payload = np.ascontiguousarray(array, dtype="<f4").tobytes()
    header = BitstreamHeader(
        width=array.shape[1],
        height=array.shape[0],
        levels=levels,
        payload_length=len(payload),
        transform=normalized_transform,
    )
    return header.to_bytes() + payload


def decode_coefficients(
    data: bytes | bytearray | memoryview,
) -> tuple[BitstreamHeader, NDArray[np.float32]]:
    """Deserialize a fixed-header Waveleet coefficient frame."""
    raw = bytes(data)
    if len(raw) < _HEADER.size:
        raise ValueError("Truncated Wavelet header.")
    header = BitstreamHeader.from_bytes(raw)
    payload = raw[_HEADER.size :]
    if len(payload) != header.payload_length:
        raise ValueError(
            f"Payload length mismatch: header declares {header.payload_length}, "
            f"found {len(payload)}."
        )
    coefficients = np.frombuffer(payload, dtype="<f4").copy()
    expected = header.width * header.height
    if coefficients.size != expected:
        raise ValueError("Coefficient payload dimensions do not match the header.")
    return header, coefficients.reshape(header.height, header.width)


def serialize_coefficients(
    coefficients: ArrayLike,
    *,
    levels: int = 1,
    transform: str = "5/3",
) -> bytes:
    return encode_coefficients(coefficients, levels=levels, transform=transform)


def deserialize_coefficients(
    data: bytes | bytearray | memoryview,
) -> tuple[BitstreamHeader, NDArray[np.float32]]:
    return decode_coefficients(data)
