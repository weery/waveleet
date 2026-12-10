import numpy as np
import pytest

from waveleet.synthetic import fast_motion_sequence, slow_detailed_sequence


@pytest.mark.parametrize("generator", [fast_motion_sequence, slow_detailed_sequence])
def test_generators_return_deterministic_rgb_sequences(generator):
    first = generator(width=48, height=32, frame_count=5, seed=7)
    second = generator(width=48, height=32, frame_count=5, seed=7)

    assert first.shape == (5, 32, 48, 3)
    assert first.dtype == np.uint8
    np.testing.assert_array_equal(first, second)
    assert np.any(first[0] != first[-1])


def test_fast_scene_changes_more_between_frames_than_slow_scene():
    fast = fast_motion_sequence(width=96, height=64, frame_count=8)
    slow = slow_detailed_sequence(width=96, height=64, frame_count=8)

    fast_change = np.abs(np.diff(fast.astype(np.int16), axis=0)).mean()
    slow_change = np.abs(np.diff(slow.astype(np.int16), axis=0)).mean()

    assert fast_change > slow_change


@pytest.mark.parametrize(
    "generator",
    [fast_motion_sequence, slow_detailed_sequence],
)
def test_generators_reject_non_positive_dimensions(generator):
    with pytest.raises(ValueError, match="must all be positive"):
        generator(width=0)
