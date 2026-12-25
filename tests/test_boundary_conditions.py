import pytest
import numpy as np

def validate_trajectory_bounds(positions: np.ndarray, field_limits: tuple[float, float]) -> bool:
    if positions.size == 0:
        return True
    x_min, x_max = field_limits
    return bool(np.all((positions >= x_min) & (positions <= x_max)))

def test_trajectory_within_field_boundaries():
    field_limits = (0.0, 16.54)
    valid_positions = np.array([1.2, 5.4, 10.8, 16.5])
    assert validate_trajectory_bounds(valid_positions, field_limits) is True

def test_trajectory_exceeds_field_boundaries():
    field_limits = (0.0, 16.54)
    invalid_positions = np.array([1.2, -0.1, 10.8, 17.0])
    assert validate_trajectory_bounds(invalid_positions, field_limits) is False

def test_empty_trajectory_bounds():
    field_limits = (0.0, 16.54)
    empty_positions = np.array([])
    assert validate_trajectory_bounds(empty_positions, field_limits) is True
