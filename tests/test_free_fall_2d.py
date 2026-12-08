import math
from src.free_fall_2d import run_experiment, simulate_fall_2d

def test_vacuum_trajectory():
    v0 = 50
    angle = math.pi/6
    g = 9.81
    dt = 0.0001

    results = simulate_fall_2d((10, 0, 0, v0, angle, dt))

    expected_t = (2 * v0 * math.sin(angle))/g
    expected_x = (v0 ** 2 * math.sin(2 * angle)) / g

    assert math.isclose(results["fall_time"], expected_t, rel_tol=0.0001)
    assert math.isclose(results["range_x"], expected_x, rel_tol=0.0001)


def vertical_drop():
    results = simulate_fall_2d((20, 0.05, 1000, 0, 0, 0.0001))
    assert results["range_x"] == 0
    assert results["fall_time"] > 0

def test_horizontal_speed():
    vertical_drop = simulate_fall_2d((10, 0.1, 1000, 0, 0, 0.001))
    horizontal_launch = simulate_fall_2d((10, 0.1, 1000, 80, 0, 0.001))
    assert horizontal_launch["fall_time"] > vertical_drop["fall_time"]
    assert horizontal_launch["range_x"] > 0

def test_heavy_mass():
    light = simulate_fall_2d((5, 0.05, 500, 50, 30, 0.001))
    heavy = simulate_fall_2d((50, 0.05, 500, 50, 30, 0.001))
    assert heavy["range_x"] > light["range_x"]
