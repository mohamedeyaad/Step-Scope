from step_scope_ros.gait_analyzer import center_of_pressure, gait_phase


def test_boundaries_never_crash():
    loaded = [900.0] * 5
    for y in (120, 160, 190, 210):  # exactly on a band edge: crashed in the 2023 GUI
        assert gait_phase(loaded, (50, y)) in {'heel_lift', 'midstance', 'foot_flat', 'initial_contact'}


def test_swing_and_heel():
    assert gait_phase([10.0] * 5, (50, 200)) == 'swing'
    assert gait_phase([900, 20, 20, 20, 20], center_of_pressure([900, 20, 20, 20, 20])) == 'initial_contact'
