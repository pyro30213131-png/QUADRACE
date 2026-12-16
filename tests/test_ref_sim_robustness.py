"""Milestone 7: tests for the NumPy reference simulator's robustness additions (python/quadrace/ref_sim.py).

Two things were added to the reference, and the Rust simulator is ported from them:

- a drone that is not the one the controller expects (`randomized_params`, and the `controller_params`
  argument of `physics_substep`): the real mass, inertia, maximum thrust, motor lag and drag change,
  while the action mapping and the rate controller keep the nominal values;
- an action delay (`policy_step_delayed`): the command that reaches the motors is a few physics
  substeps old, which can be more than one policy step.

One behaviour per test, named after what it checks. The Rust side of the same behaviours is compared
with these functions in `tests/test_randomization.py`.
"""

from pathlib import Path

import numpy as np
import pytest

from quadrace import ref_sim
from quadrace.ref_sim import RATES, STATE_SIZE, THRUST

REPO_ROOT = Path(__file__).resolve().parent.parent
DT = 1.0 / 500.0


@pytest.fixture(scope="module")
def nominal() -> ref_sim.DroneParams:
    return ref_sim.load_drone_params(REPO_ROOT / "configs" / "drone_swift.yaml")


def moving_state(nominal: ref_sim.DroneParams) -> np.ndarray:
    """A tilted, moving, spinning state, so that every term of the dynamics matters."""
    state = ref_sim.hover_state(nominal, np.array([0.5, -0.3, 2.0]))
    state[ref_sim.QUAT] = ref_sim.quat_normalize(np.array([0.95, 0.1, -0.2, 0.15]))
    state[ref_sim.VEL] = [3.0, -1.0, 0.5]
    state[RATES] = [0.4, -0.3, 0.2]
    return state


ACTION = np.array([0.1, 0.5, -0.4, 0.3])
PREVIOUS = np.array([[-0.2, -0.6, 0.2, -0.1], [0.4, 0.1, 0.7, -0.5]])  # the previous action, and the one before


def test_a_delay_of_zero_is_exactly_the_plain_policy_step(nominal: ref_sim.DroneParams) -> None:
    state = moving_state(nominal)
    delayed = ref_sim.policy_step_delayed(nominal, nominal, state, ACTION, PREVIOUS, 0)
    assert np.array_equal(delayed, ref_sim.policy_step(nominal, state, ACTION))


def test_a_delay_of_one_policy_step_flies_the_previous_action(nominal: ref_sim.DroneParams) -> None:
    state = moving_state(nominal)
    delayed = ref_sim.policy_step_delayed(nominal, nominal, state, ACTION, PREVIOUS, 10)
    assert np.array_equal(delayed, ref_sim.policy_step(nominal, state, PREVIOUS[0]))


def test_a_delay_of_two_policy_steps_flies_the_action_before_the_previous_one(nominal: ref_sim.DroneParams) -> None:
    state = moving_state(nominal)
    delayed = ref_sim.policy_step_delayed(nominal, nominal, state, ACTION, PREVIOUS, 20)
    assert np.array_equal(delayed, ref_sim.policy_step(nominal, state, PREVIOUS[1]))


def test_a_delay_of_five_substeps_flies_five_on_the_previous_action_then_five_on_the_new_one(
    nominal: ref_sim.DroneParams,
) -> None:
    state = moving_state(nominal)
    expected = state
    for k in range(10):
        a = PREVIOUS[0] if k < 5 else ACTION
        thrust_cmd, omega_cmd_b = ref_sim.action_to_commands(nominal, a)
        expected = ref_sim.physics_substep(nominal, expected, thrust_cmd, omega_cmd_b, DT)
    delayed = ref_sim.policy_step_delayed(nominal, nominal, state, ACTION, PREVIOUS, 5)
    assert np.array_equal(delayed, expected)


def test_a_delay_of_fifteen_substeps_flies_five_on_the_older_action_then_five_on_the_previous_one(
    nominal: ref_sim.DroneParams,
) -> None:
    # 15 substeps late: substep k uses the command from k - 15, so k = 0..4 the one before the previous
    # step's (10 + 5 back), and k = 5..9 the previous step's.
    state = moving_state(nominal)
    expected = state
    for k in range(10):
        a = PREVIOUS[1] if k < 5 else PREVIOUS[0]
        thrust_cmd, omega_cmd_b = ref_sim.action_to_commands(nominal, a)
        expected = ref_sim.physics_substep(nominal, expected, thrust_cmd, omega_cmd_b, DT)
    delayed = ref_sim.policy_step_delayed(nominal, nominal, state, ACTION, PREVIOUS, 15)
    assert np.array_equal(delayed, expected)


@pytest.mark.parametrize("bad_delay", [-1, 21])
def test_a_delay_outside_zero_to_two_policy_steps_is_refused(nominal: ref_sim.DroneParams, bad_delay: int) -> None:
    with pytest.raises(ValueError, match="delay_substeps"):
        ref_sim.policy_step_delayed(nominal, nominal, moving_state(nominal), ACTION, PREVIOUS, bad_delay)


def test_a_previous_action_history_of_the_wrong_shape_is_refused(nominal: ref_sim.DroneParams) -> None:
    with pytest.raises(ValueError, match="previous_actions"):
        ref_sim.policy_step_delayed(nominal, nominal, moving_state(nominal), ACTION, PREVIOUS[:1], 0)


def test_randomized_params_scales_exactly_the_values_it_is_told_to(nominal: ref_sim.DroneParams) -> None:
    actual = ref_sim.randomized_params(nominal, mass=1.1, inertia=0.9, thrust_max=1.05, time_constant=0.8)
    assert actual.mass == nominal.mass * 1.1
    assert np.array_equal(actual.inertia_diag_b, nominal.inertia_diag_b * 0.9)
    assert actual.thrust_max == nominal.thrust_max * 1.05
    assert actual.motor_time_constant == nominal.motor_time_constant * 0.8
    # Everything else is untouched.
    for name in ("arm_length", "thrust_min", "yaw_torque_coeff", "gravity", "physics_hz", "policy_hz", "drag_enabled"):
        assert getattr(actual, name) == getattr(nominal, name), name
    assert np.array_equal(actual.max_rates_b, nominal.max_rates_b)
    assert np.array_equal(actual.rate_gain_kp, nominal.rate_gain_kp)
    assert np.array_equal(actual.drag_linear, nominal.drag_linear)


def test_a_drag_factor_switches_drag_on_and_scales_it_but_no_factor_leaves_it_alone(
    nominal: ref_sim.DroneParams,
) -> None:
    assert not nominal.drag_enabled
    untouched = ref_sim.randomized_params(nominal, mass=1.1)
    assert not untouched.drag_enabled
    with_drag = ref_sim.randomized_params(nominal, drag=1.5)
    assert with_drag.drag_enabled
    assert np.allclose(with_drag.drag_linear, nominal.drag_linear * 1.5, rtol=0, atol=1e-15)
    zero_drag = ref_sim.randomized_params(nominal, drag=0.0)
    assert zero_drag.drag_enabled and not np.any(zero_drag.drag_linear)


def test_a_randomized_drone_with_all_factors_one_flies_the_same_as_the_nominal_one(nominal: ref_sim.DroneParams) -> None:
    state = moving_state(nominal)
    same = ref_sim.randomized_params(nominal)
    delayed = ref_sim.policy_step_delayed(nominal, same, state, ACTION, PREVIOUS, 3)
    assert np.array_equal(delayed, ref_sim.policy_step_delayed(nominal, nominal, state, ACTION, PREVIOUS, 3))


def test_the_rate_controller_does_not_know_the_real_inertia(nominal: ref_sim.DroneParams) -> None:
    # Command a roll rate from rest. With a 10% heavier inertia and a controller that still believes
    # the nominal one, the same torque spins the drone up 1/1.1 as fast (exactly so after one substep:
    # the torque is the same, and omega is zero so the gyroscopic term is zero). A controller that
    # knew the real inertia would cancel the difference, which would make randomizing it pointless.
    state = ref_sim.hover_state(nominal, np.array([0.0, 0.0, 2.0]))
    hover_thrust = nominal.mass * nominal.gravity
    omega_cmd_b = np.array([2.0, 0.0, 0.0])
    heavy = ref_sim.randomized_params(nominal, inertia=1.1)

    plain = ref_sim.physics_substep(nominal, state, hover_thrust, omega_cmd_b, DT)
    heavy_unaware = ref_sim.physics_substep(heavy, state, hover_thrust, omega_cmd_b, DT, controller_params=nominal)
    heavy_aware = ref_sim.physics_substep(heavy, state, hover_thrust, omega_cmd_b, DT, controller_params=heavy)

    assert plain[RATES][0] > 0.0
    assert heavy_unaware[RATES][0] == pytest.approx(plain[RATES][0] / 1.1, rel=1e-9)
    assert heavy_aware[RATES][0] == pytest.approx(plain[RATES][0], rel=1e-9)


def test_maximum_thrust_is_the_motors_real_limit_and_not_the_action_scale(nominal: ref_sim.DroneParams) -> None:
    # Full throttle for a second: each motor settles at the real maximum, 0.9 of the nominal one.
    # The commanded thrust still comes from the nominal maximum (4 f_max_nominal), so the clamp is what limits it.
    weak = ref_sim.randomized_params(nominal, thrust_max=0.9)
    state = ref_sim.hover_state(nominal, np.array([0.0, 0.0, 50.0]))
    full_throttle = np.array([1.0, 0.0, 0.0, 0.0])
    for _ in range(50):
        state = ref_sim.policy_step_delayed(nominal, weak, state, full_throttle, np.tile(full_throttle, (2, 1)), 0)
    assert state[THRUST] == pytest.approx(np.full(4, 0.9 * nominal.thrust_max), rel=1e-6)


def test_the_state_stays_valid_for_the_extreme_corners_of_the_randomization(nominal: ref_sim.DroneParams) -> None:
    # The corners of the handoff's ranges, at the held-out width (1.5 times), with the longest delay.
    state = moving_state(nominal)
    for mass in (0.85, 1.15):
        for time_constant in (0.7, 1.3):
            actual = ref_sim.randomized_params(
                nominal, mass=mass, inertia=mass, thrust_max=2.0 - mass, time_constant=time_constant, drag=3.0
            )
            out = state
            for _ in range(25):
                out = ref_sim.policy_step_delayed(nominal, actual, out, ACTION, PREVIOUS, 15)
            assert out.shape == (STATE_SIZE,) and np.all(np.isfinite(out))
