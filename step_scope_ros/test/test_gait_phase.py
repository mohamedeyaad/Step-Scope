from step_scope_ros.gait_analyzer import center_of_pressure, gait_phase, StepTimer


def test_boundaries_never_crash():
    loaded = [900.0] * 5
    for y in (120, 160, 190, 210):  # exactly on a band edge: crashed in the 2023 GUI
        assert gait_phase(loaded, (50, y)) in {'heel_lift', 'midstance', 'foot_flat', 'initial_contact'}


def test_swing_and_heel():
    assert gait_phase([10.0] * 5, (50, 200)) == 'swing'
    assert gait_phase([900, 20, 20, 20, 20], center_of_pressure([900, 20, 20, 20, 20])) == 'initial_contact'


def test_step_timer():
    timer = StepTimer()
    events = []
    # 1.0 s strides: stance 0.0-0.6 s, swing 0.6-1.0 s, repeated
    for i in range(30):
        t = i * 0.1
        events.append(timer.update((t % 1.0) < 0.6, t))
    params = [p for _, p in events if p]
    assert abs(params[0]['stride_time_s'] - 1.0) < 1e-6
    assert abs(params[0]['cadence_steps_min'] - 120.0) < 1e-6
    assert abs(params[0]['stance_percent'] - 60.0) < 1e-6


def test_pause_is_not_a_stride():
    timer = StepTimer()
    timer.update(False, 0.0)
    timer.update(True, 0.5)    # heel strike
    timer.update(False, 1.0)
    _, params = timer.update(True, 5.0)  # 4.5 s later: person stopped
    assert params is None
