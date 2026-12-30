from analysis_rcs.timing.delta_tick import calculate_delta_system_tick


def test_delta_no_rollover():
    assert calculate_delta_system_tick(100, 150) == 50


def test_delta_rollover():
    assert calculate_delta_system_tick(65530, 5) == 11
