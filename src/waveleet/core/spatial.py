"""Separable 2D Haar and 5/3 spatial wavelet transforms."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _prepare(array_like: ArrayLike) -> tuple[NDArray[np.float64], tuple[int, int]]:
    array = np.asarray(array_like)
    if array.ndim != 2:
        raise ValueError("Spatial wavelet input must be a 2D array.")
    if array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError("Spatial wavelet input dimensions must be positive.")

    original_shape = (array.shape[0], array.shape[1])
    padded = np.asarray(array, dtype=np.float64)
    pad_height = padded.shape[0] % 2
    pad_width = padded.shape[1] % 2
    if pad_height or pad_width:
        padded = np.pad(
            padded,
            ((0, pad_height), (0, pad_width)),
            mode="edge",
        )
    return padded, original_shape


def haar_forward_1d(
    values: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Split an even-length 1D signal into averages and differences."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("Haar 1D input must be a 1D array.")
    if array.size == 0:
        return array.copy(), array.copy()
    if array.size % 2:
        array = np.pad(array, (0, 1), mode="edge")
    pairs = array.reshape(-1, 2)
    return (pairs[:, 0] + pairs[:, 1]) / 2.0, (pairs[:, 0] - pairs[:, 1]) / 2.0


def haar_inverse_1d(lows: ArrayLike, highs: ArrayLike) -> NDArray[np.float64]:
    """Merge averages and differences into an even-length 1D signal."""
    low = np.asarray(lows, dtype=np.float64)
    high = np.asarray(highs, dtype=np.float64)
    if low.ndim != 1 or high.ndim != 1:
        raise ValueError("Haar coefficients must be 1D arrays.")
    if low.shape != high.shape:
        raise ValueError("Haar low and high coefficient counts must match.")
    restored = np.empty(low.size * 2, dtype=np.float64)
    restored[0::2] = low + high
    restored[1::2] = low - high
    return restored


def haar_2d(values: ArrayLike, levels: int = 1) -> NDArray[np.float64]:
    """Apply a separable Haar transform."""
    if levels < 1:
        raise ValueError("levels must be at least 1.")
    result, _ = _prepare(values)
    height, width = result.shape

    for _ in range(levels):
        if height < 2 or width < 2 or height % 2 or width % 2:
            break

        low_width = width // 2
        low_height = height // 2
        block = result[:height, :width].copy()

        row_lows = np.empty((height, low_width), dtype=np.float64)
        row_highs = np.empty((height, low_width), dtype=np.float64)
        for row_index in range(height):
            row_lows[row_index], row_highs[row_index] = haar_forward_1d(
                block[row_index, :width]
            )

        ll = np.empty((low_height, low_width), dtype=np.float64)
        lh = np.empty((low_height, low_width), dtype=np.float64)
        hl = np.empty((low_height, low_width), dtype=np.float64)
        hh = np.empty((low_height, low_width), dtype=np.float64)
        for column_index in range(low_width):
            ll[:, column_index], hl[:, column_index] = haar_forward_1d(
                row_lows[:, column_index]
            )
            lh[:, column_index], hh[:, column_index] = haar_forward_1d(
                row_highs[:, column_index]
            )

        result[:low_height, :low_width] = ll
        result[:low_height, low_width:width] = lh
        result[low_height:height, :low_width] = hl
        result[low_height:height, low_width:width] = hh
        height, width = low_height, low_width

    return result


def inverse_haar_2d(
    coefficients: ArrayLike,
    levels: int = 1,
    shape: tuple[int, int] | None = None,
) -> NDArray[np.float64]:
    """Inverse a separable Haar transform."""
    if levels < 1:
        raise ValueError("levels must be at least 1.")
    result = np.asarray(coefficients, dtype=np.float64)
    if result.ndim != 2:
        raise ValueError("Haar coefficients must be a 2D array.")

    height, width = result.shape
    sizes: list[tuple[int, int]] = []
    active_height, active_width = height, width
    for _ in range(levels):
        if (
            active_height < 2
            or active_width < 2
            or active_height % 2
            or active_width % 2
        ):
            break
        sizes.append((active_height, active_width))
        active_height //= 2
        active_width //= 2

    for active_height, active_width in reversed(sizes):
        low_height = active_height // 2
        low_width = active_width // 2

        ll = result[:low_height, :low_width]
        lh = result[:low_height, low_width:active_width]
        hl = result[low_height:active_height, :low_width]
        hh = result[low_height:active_height, low_width:active_width]

        row_lows = np.empty((active_height, low_width), dtype=np.float64)
        row_highs = np.empty((active_height, low_width), dtype=np.float64)
        for column_index in range(low_width):
            row_lows[:, column_index] = haar_inverse_1d(
                ll[:, column_index], hl[:, column_index]
            )
            row_highs[:, column_index] = haar_inverse_1d(
                lh[:, column_index], hh[:, column_index]
            )

        reconstructed = np.empty((active_height, active_width), dtype=np.float64)
        for row_index in range(active_height):
            reconstructed[row_index] = haar_inverse_1d(
                row_lows[row_index],
                row_highs[row_index],
            )
        result[:active_height, :active_width] = reconstructed

    if shape is not None:
        result = result[: shape[0], : shape[1]]
    return result


def _lift_forward_1d(
    values: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    length = values.shape[0]
    low_count = (length + 1) // 2
    high_count = length // 2
    evens = values[0:length:2]
    odds = values[1:length:2]
    lows = np.empty(low_count, dtype=np.float64)
    highs = np.empty(high_count, dtype=np.float64)

    for index in range(high_count):
        left = evens[index]
        right = evens[index + 1] if index + 1 < low_count else left
        highs[index] = odds[index] - 0.5 * (left + right)

    for index in range(low_count):
        previous = highs[index - 1] if index > 0 else 0.0
        following = highs[index] if index < high_count else 0.0
        lows[index] = evens[index] + 0.25 * (previous + following)

    return lows, highs


def _lift_inverse_1d(
    lows: NDArray[np.float64], highs: NDArray[np.float64]
) -> NDArray[np.float64]:
    low_count = lows.shape[0]
    high_count = highs.shape[0]
    evens = np.empty(low_count, dtype=np.float64)
    odds = np.empty(high_count, dtype=np.float64)

    for index in range(low_count):
        previous = highs[index - 1] if index > 0 else 0.0
        following = highs[index] if index < high_count else 0.0
        evens[index] = lows[index] - 0.25 * (previous + following)

    for index in range(high_count):
        left = evens[index]
        right = evens[index + 1] if index + 1 < low_count else left
        odds[index] = highs[index] + 0.5 * (left + right)

    restored = np.empty(low_count + high_count, dtype=np.float64)
    restored[0::2] = evens
    restored[1::2] = odds
    return restored


def dwt_2d(
    values: ArrayLike,
    levels: int = 1,
    wavelet: str = "5/3",
) -> NDArray[np.float64]:
    """Apply a separable 2D Haar or 5/3 LeGall transform."""
    if wavelet.lower() in {"haar", "haar2"}:
        return haar_2d(values, levels)
    if wavelet.lower() not in {"5/3", "cdf53", "le-gall", "legall"}:
        raise ValueError("Unsupported wavelet. Use 'haar' or '5/3'.")
    if levels < 1:
        raise ValueError("levels must be at least 1.")

    result, original_shape = _prepare(values)
    height, width = result.shape

    for _ in range(levels):
        if height < 2 or width < 2:
            break

        low_height = (height + 1) // 2
        low_width = (width + 1) // 2
        block = result[:height, :width].copy()

        row_lows = np.empty((height, low_width), dtype=np.float64)
        row_highs = np.empty((height, width - low_width), dtype=np.float64)
        for row_index in range(height):
            row_lows[row_index], row_highs[row_index] = _lift_forward_1d(
                block[row_index, :width]
            )

        ll = np.empty((low_height, low_width), dtype=np.float64)
        lh = np.empty((low_height, row_highs.shape[1]), dtype=np.float64)
        hl = np.empty((height - low_height, low_width), dtype=np.float64)
        hh = np.empty((height - low_height, row_highs.shape[1]), dtype=np.float64)

        for column_index in range(low_width):
            ll[:, column_index], hl[:, column_index] = _lift_forward_1d(
                row_lows[:, column_index]
            )
        for column_index in range(row_highs.shape[1]):
            lh[:, column_index], hh[:, column_index] = _lift_forward_1d(
                row_highs[:, column_index]
            )

        result[:low_height, :low_width] = ll
        result[:low_height, low_width:width] = lh
        result[low_height:height, :low_width] = hl
        result[low_height:height, low_width:width] = hh
        height, width = low_height, low_width

    return result[: original_shape[0], : original_shape[1]]


def inverse_dwt_2d(
    coefficients: ArrayLike,
    levels: int = 1,
    wavelet: str = "5/3",
    shape: tuple[int, int] | None = None,
) -> NDArray[np.float64]:
    """Inverse a separable 2D Haar or 5/3 LeGall transform."""
    if wavelet.lower() in {"haar", "haar2"}:
        return inverse_haar_2d(coefficients, levels, shape)
    if wavelet.lower() not in {"5/3", "cdf53", "le-gall", "legall"}:
        raise ValueError("Unsupported wavelet. Use 'haar' or '5/3'.")
    if levels < 1:
        raise ValueError("levels must be at least 1.")

    result = np.asarray(coefficients, dtype=np.float64)
    if result.ndim != 2:
        raise ValueError("Wavelet coefficients must be a 2D array.")

    height, width = result.shape
    sizes: list[tuple[int, int]] = []
    active_height, active_width = height, width
    for _ in range(levels):
        if active_height < 2 or active_width < 2:
            break
        sizes.append((active_height, active_width))
        active_height = (active_height + 1) // 2
        active_width = (active_width + 1) // 2

    for active_height, active_width in reversed(sizes):
        low_height = (active_height + 1) // 2
        low_width = (active_width + 1) // 2

        ll = result[:low_height, :low_width]
        lh = result[:low_height, low_width:active_width]
        hl = result[low_height:active_height, :low_width]
        hh = result[low_height:active_height, low_width:active_width]

        row_lows = np.empty((active_height, low_width), dtype=np.float64)
        row_highs = np.empty(
            (active_height, active_width - low_width), dtype=np.float64
        )
        for column_index in range(low_width):
            row_lows[:, column_index] = _lift_inverse_1d(
                ll[:, column_index],
                hl[:, column_index],
            )
        for column_index in range(row_highs.shape[1]):
            row_highs[:, column_index] = _lift_inverse_1d(
                lh[:, column_index],
                hh[:, column_index],
            )

        restored = np.empty((active_height, active_width), dtype=np.float64)
        for row_index in range(active_height):
            low = row_lows[row_index]
            high = row_highs[row_index]
            restored[row_index] = _lift_inverse_1d(low, high)

        result[:active_height, :active_width] = restored

    if shape is not None:
        result = result[: shape[0], : shape[1]]
    return result


# Direct, discoverable aliases for callers.
forward_2d = dwt_2d
inverse_2d = inverse_dwt_2d
