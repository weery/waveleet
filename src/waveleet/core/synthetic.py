"""Deterministic synthetic image sequences for codec experiments."""

import numpy as np
from numpy.typing import NDArray

RGBSequence = NDArray[np.uint8]


def fast_motion_sequence(
    width: int = 160,
    height: int = 96,
    frame_count: int = 24,
    seed: int | None = 0,
) -> RGBSequence:
    """Create a high-contrast sequence with rapidly moving patterns and shapes.

    Returns an RGB array with shape ``(frame_count, height, width, 3)``.
    """
    _validate_dimensions(width, height, frame_count)

    rng = np.random.default_rng(seed)
    y, x = np.indices((height, width))
    frames = np.empty((frame_count, height, width, 3), dtype=np.uint8)
    base_colors = np.array(((28, 48, 96), (220, 176, 56)))
    color_variation = rng.integers(-12, 13, size=(2, 3))
    colors = np.clip(base_colors + color_variation, 0, 255).astype(np.uint8)

    for frame_index in range(frame_count):
        checker = ((x + frame_index * 6) // 8 + (y + frame_index * 4) // 8) % 2
        image = colors[checker].copy()

        rectangle_x = (frame_index * 13) % width
        rectangle_y = (frame_index * 9) % height
        rectangle = ((x - rectangle_x) % width < max(4, width // 8)) & (
            (y - rectangle_y) % height < max(4, height // 6)
        )
        image[rectangle] = (240, 56, 72)

        circle_x = (width // 2 + frame_index * 17) % width
        circle_y = (height // 2 + frame_index * 11) % height
        radius = max(3, min(width, height) // 12)
        circle = (x - circle_x) ** 2 + (y - circle_y) ** 2 <= radius**2
        image[circle] = (48, 224, 176)
        frames[frame_index] = image

    return frames


def slow_detailed_sequence(
    width: int = 160,
    height: int = 96,
    frame_count: int = 24,
    seed: int | None = 0,
) -> RGBSequence:
    """Create a slowly changing sequence with a richly textured background.

    Returns an RGB array with shape ``(frame_count, height, width, 3)``.
    """
    _validate_dimensions(width, height, frame_count)

    rng = np.random.default_rng(seed)
    y, x = np.indices((height, width), dtype=np.float64)
    fine_detail = rng.normal(0.0, 7.0, size=(height, width))
    frames = np.empty((frame_count, height, width, 3), dtype=np.uint8)

    for frame_index in range(frame_count):
        slow_phase = frame_index * 0.035
        broad = np.sin((x + slow_phase) * 0.11 + np.sin(y * 0.07))
        fine = np.sin((x + slow_phase * 0.4) * 0.53 + y * 0.31)
        crosshatch = np.sin(x * 0.27 - y * 0.39 + slow_phase * 0.6)

        image = np.empty((height, width, 3), dtype=np.float64)
        image[..., 0] = 126 + 42 * broad + 25 * fine + fine_detail
        image[..., 1] = (
            132 + 38 * np.sin(y * 0.12 + x * 0.08) + 28 * crosshatch + fine_detail
        )
        image[..., 2] = 128 + 36 * broad - 27 * fine + 24 * crosshatch + fine_detail

        center_x = (width * 0.28 + frame_index * 0.45) % width
        center_y = height * 0.58 + np.sin(frame_index * 0.12) * height * 0.04
        radius = max(3.0, min(width, height) * 0.09)
        subject = (x - center_x) ** 2 + (y - center_y) ** 2 <= radius**2
        image[subject] = (224, 112, 64)

        frames[frame_index] = np.clip(np.rint(image), 0, 255).astype(np.uint8)

    return frames


def _validate_dimensions(width: int, height: int, frame_count: int) -> None:
    if width <= 0 or height <= 0 or frame_count <= 0:
        raise ValueError("width, height, and frame_count must all be positive")
