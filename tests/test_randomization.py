"""Milestone 7: domain randomization, command delay and observation noise in the Rust simulator.

The physics behind the randomization is compared with the NumPy reference (`ref_sim.randomized_params`
and `ref_sim.policy_step_delayed`, tested on their own in tests/test_ref_sim_robustness.py): the
simulator reports which episode physics it drew (`QuadSim.episode_physics`), the test builds the same
drone in NumPy and flies the same actions. The draws themselves (their ranges, spread, seeding and
independence of the thread count) and the observation noise are checked statistically, since the NumPy
and Rust random number generators are different. The gate-shift rules are checked in the Rust tests
(`race.rs`), where a single gate can be placed exactly.
"""

import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

import quadsim
from quadrace import ref_sim

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS = REPO_ROOT / "configs"
OBS_DIM = 43


def load(name: str) -> dict:
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def drone_cfg() -> dict:
    return load("drone_swift.yaml")


@pytest.fixture(scope="module")
def track_cfg() -> dict:
    return load("track_split_s.yaml")


def with_randomization(track_cfg: dict, scale: float, **changes) -> dict:
    cfg = copy.deepcopy(track_cfg)
    cfg["randomization"]["scale"] = scale
    cfg["randomization"].update(changes)
    return cfg


def only(track_cfg: dict, scale: float = 1.0, **kept) -> dict:
    """The randomization with every range zero except the ones named in `kept`."""
    cfg = copy.deepcopy(track_cfg)
    for key in ("mass", "inertia", "thrust_max", "time_constant", "drag_max", "delay_max_ms", "gate_shift",
                "noise_velocity", "noise_rates", "noise_corners"):
        cfg["randomization"][key] = kept.get(key, 0.0)
    cfg["randomization"]["scale"] = scale
    cfg["randomization"]["gates_visible"] = kept.get("gates_visible", False)
    return cfg


def random_actions(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.uniform(-1.0, 1.0, size=(n, 4)).astype(np.float32)


# ---------------------------------------------------------------- switched off


def test_randomization_off_is_the_same_simulation_as_a_track_file_without_the_section(drone_cfg, track_cfg) -> None:
    without = copy.deepcopy(track_cfg)
    del without["randomization"]
    a = quadsim.QuadSim(32, drone_cfg, track_cfg, seed=5, num_threads=1)  # scale 0 in the file
    b = quadsim.QuadSim(32, drone_cfg, without, seed=5, num_threads=1)
    assert np.array_equal(a.reset(), b.reset())
    rng = np.random.default_rng(1)
    for _ in range(200):
        actions = random_actions(rng, 32)
        out_a, out_b = a.step(actions), b.step(actions)
        for x, y in zip(out_a[:5], out_b[:5], strict=True):
            assert np.array_equal(x, y)
    assert np.array_equal(a.get_state(), b.get_state())


def test_with_randomization_off_the_episode_physics_are_nominal(drone_cfg, track_cfg) -> None:
    sim = quadsim.QuadSim(16, drone_cfg, track_cfg, seed=0)
    sim.reset()
    scales, shifts = sim.episode_physics()
    assert scales.shape == (16, 6) and shifts.shape == (16, sim.num_gates, 3)
    assert np.all(scales[:, :4] == 1.0) and np.all(np.isnan(scales[:, 4])) and np.all(scales[:, 5] == 0.0)
    assert not np.any(shifts)


def test_episode_physics_needs_a_race_task(drone_cfg) -> None:
    sim = quadsim.QuadSim(2, drone_cfg)
    with pytest.raises(ValueError, match="race"):
        sim.episode_physics()


# ---------------------------------------------------------------- the draws


@pytest.mark.parametrize(
    ("scale", "fractions", "drag_top", "delay_top", "shift"),
    [(1.0, (0.10, 0.10, 0.10, 0.20), 2.0, 10, 0.10), (1.5, (0.15, 0.15, 0.15, 0.30), 3.0, 15, 0.15)],
)
def test_the_draws_fill_the_training_and_held_out_ranges_and_stay_inside(
    drone_cfg, track_cfg, scale, fractions, drag_top, delay_top, shift
) -> None:
    sim = quadsim.QuadSim(8192, drone_cfg, with_randomization(track_cfg, scale), seed=3)
    sim.reset()
    scales, shifts = sim.episode_physics()
    for column, fraction in enumerate(fractions):  # mass, inertia, max thrust, motor lag
        low, high = scales[:, column].min(), scales[:, column].max()
        assert 1.0 - fraction <= low < 1.0 - 0.99 * fraction, (column, low)
        assert 1.0 + 0.99 * fraction < high <= 1.0 + fraction, (column, high)
        assert scales[:, column].mean() == pytest.approx(1.0, abs=0.01)
    drag = scales[:, 4]
    assert 0.0 <= drag.min() < 0.01 * drag_top and 0.99 * drag_top < drag.max() <= drag_top
    delay = scales[:, 5]
    assert set(np.unique(delay)) == set(range(delay_top + 1))  # every whole number of substeps from 0 up
    assert shifts.min() >= -shift and shifts.max() <= shift
    assert shifts.min() < -0.99 * shift and shifts.max() > 0.99 * shift


def test_every_drone_gets_its_own_draw(drone_cfg, track_cfg) -> None:
    sim = quadsim.QuadSim(64, drone_cfg, with_randomization(track_cfg, 1.0), seed=0)
    sim.reset()
    scales, shifts = sim.episode_physics()
    assert len(np.unique(scales[:, 0])) == 64 and len(np.unique(shifts[:, 0, 0])) == 64


def test_a_new_episode_draws_new_physics(drone_cfg, track_cfg) -> None:
    sim = quadsim.QuadSim(8, drone_cfg, with_randomization(track_cfg, 1.0), seed=0)
    sim.reset()
    first, _ = sim.episode_physics()
    sim.reset()  # the generators carry on, so every drone starts a different episode
    second, _ = sim.episode_physics()
    assert not np.array_equal(first[:, 0], second[:, 0])


def test_the_same_seed_gives_the_same_draws_and_another_seed_does_not(drone_cfg, track_cfg) -> None:
    cfg = with_randomization(track_cfg, 1.0)
    draws = []
    for seed in (7, 7, 8):
        sim = quadsim.QuadSim(32, drone_cfg, cfg, seed=seed)
        sim.reset()
        draws.append(sim.episode_physics())
    assert np.array_equal(draws[0][0], draws[1][0], equal_nan=True) and np.array_equal(draws[0][1], draws[1][1])
    assert not np.array_equal(draws[0][0], draws[2][0], equal_nan=True)


def test_randomized_runs_are_identical_for_one_thread_and_many(drone_cfg, track_cfg) -> None:
    # Wild actions end episodes often, so many resets (and so many new draws) happen on the way.
    cfg = with_randomization(track_cfg, 1.0)
    sims = [quadsim.QuadSim(128, drone_cfg, cfg, seed=11, num_threads=t) for t in (1, 8)]
    for sim in sims:
        sim.reset()
    rng = np.random.default_rng(2)
    ended = 0
    for _ in range(300):
        actions = random_actions(rng, 128)
        outs = [sim.step(actions) for sim in sims]
        ended += int(np.sum(outs[0][2] | outs[0][3]))
        for x, y in zip(outs[0][:5], outs[1][:5], strict=True):
            assert np.array_equal(x, y)
    assert ended > 50, "the test must exercise resets"
    assert np.array_equal(sims[0].get_state(), sims[1].get_state())
    for x, y in zip(sims[0].episode_physics(), sims[1].episode_physics(), strict=True):
        assert np.array_equal(x, y, equal_nan=True)


# ---------------------------------------------------------------- the physics, against NumPy


def reference_flight(drone_cfg, scales, states, actions_seq):
    """Fly the drones the simulator drew in NumPy; return the states after every policy step."""
    nominal = ref_sim.load_drone_params(CONFIGS / "drone_swift.yaml")
    n = len(states)
    actual = [
        ref_sim.randomized_params(
            nominal,
            mass=scales[i, 0],
            inertia=scales[i, 1],
            thrust_max=scales[i, 2],
            time_constant=scales[i, 3],
            drag=None if np.isnan(scales[i, 4]) else scales[i, 4],
        )
        for i in range(n)
    ]
    # Before its first action a drone is taken to have been commanded hover (for its own mass).
    # That is the action whose thrust command, through the nominal mapping, is this drone's weight, with zero rates.
    history = [np.tile([np.clip(_hover_a0(nominal, actual[i]), -1.0, 1.0), 0.0, 0.0, 0.0], (2, 1)) for i in range(n)]
    current = [s.copy() for s in states]
    out = []
    for actions in actions_seq:
        for i in range(n):
            a = actions[i].astype(np.float64)
            current[i] = ref_sim.policy_step_delayed(
                nominal, actual[i], current[i], a, history[i], int(scales[i, 5])
            )
            history[i] = np.stack([np.clip(a, -1.0, 1.0), history[i][0]])
        out.append(np.array(current))
    return out


def _hover_a0(nominal, actual) -> float:
    return 2.0 * (actual.mass * actual.gravity) / (4.0 * nominal.thrust_max) - 1.0


@pytest.mark.parametrize("scale", [1.0, 1.5])
def test_randomized_physics_and_delay_agree_with_the_numpy_reference(drone_cfg, track_cfg, scale) -> None:
    n = 16
    cfg = only(
        track_cfg,
        scale=scale,
        mass=0.10, inertia=0.10, thrust_max=0.10, time_constant=0.20, drag_max=2.0, delay_max_ms=20.0,
    )
    sim = quadsim.QuadSim(n, drone_cfg, cfg, seed=21, num_threads=2)
    sim.reset()
    scales, _ = sim.episode_physics()
    assert len(np.unique(scales[:, 5])) > 3, "the 16 drones should have different delays"

    rng = np.random.default_rng(4)
    nominal = ref_sim.load_drone_params(CONFIGS / "drone_swift.yaml")
    states = []
    for i in range(n):  # a tilted, drifting, spinning drone in the middle of the track box, away from every gate
        s = ref_sim.hover_state(nominal, np.array([3.0, 1.0, 5.5]) + rng.normal(scale=0.3, size=3))
        s[ref_sim.QUAT] = ref_sim.quat_normalize(np.array([1.0, *rng.normal(scale=0.1, size=3)]))
        s[ref_sim.VEL] = rng.normal(scale=0.5, size=3)
        s[ref_sim.RATES] = rng.normal(scale=0.2, size=3)
        s[ref_sim.THRUST] = nominal.mass * nominal.gravity / 4.0
        states.append(s)
    sim.set_state(np.array(states))

    actions_seq = [rng.uniform(-0.4, 0.4, size=(n, 4)).astype(np.float32) for _ in range(25)]  # half a second
    expected = reference_flight(drone_cfg, scales, states, actions_seq)
    for step, actions in enumerate(actions_seq):
        _, _, terminated, truncated, _, _ = sim.step(actions)
        assert not np.any(terminated | truncated), f"an episode ended at step {step}: pick a quieter spot"
        got = sim.get_state()
        np.testing.assert_allclose(got[:, 0:3], expected[step][:, 0:3], rtol=0, atol=1e-9, err_msg=f"position, step {step}")
        np.testing.assert_allclose(got[:, 7:17], expected[step][:, 7:17], rtol=0, atol=1e-8, err_msg=f"velocity, rates, thrust, step {step}")
        # Quaternions are compared up to sign.
        sign = np.sign(np.sum(got[:, 3:7] * expected[step][:, 3:7], axis=1, keepdims=True))
        np.testing.assert_allclose(got[:, 3:7] * sign, expected[step][:, 3:7], rtol=0, atol=1e-9, err_msg=f"attitude, step {step}")


def test_the_randomization_really_changes_how_the_drone_flies(drone_cfg, track_cfg) -> None:
    # Guards the test above: with the physics drawn, the drones must differ from the nominal ones.
    sims = {
        "nominal": quadsim.QuadSim(8, drone_cfg, track_cfg, seed=1),
        "random": quadsim.QuadSim(8, drone_cfg, only(track_cfg, 1.0, mass=0.1, drag_max=2.0, delay_max_ms=20.0), seed=1),
    }
    nominal = ref_sim.load_drone_params(CONFIGS / "drone_swift.yaml")
    state = np.tile(ref_sim.hover_state(nominal, np.array([3.0, 1.0, 5.5])), (8, 1))
    state[:, ref_sim.VEL] = [4.0, 0.0, 0.0]
    for sim in sims.values():
        sim.reset()
        sim.set_state(state)
    action = np.zeros((8, 4), np.float32)
    for _ in range(10):
        for sim in sims.values():
            sim.step(action)
    assert np.max(np.abs(sims["nominal"].get_state()[:, 0:3] - sims["random"].get_state()[:, 0:3])) > 0.01


# ---------------------------------------------------------------- observation noise and the gate switch


def test_observation_noise_has_the_configured_spread_and_only_touches_velocity_rates_and_corners(
    drone_cfg, track_cfg
) -> None:
    n = 4096
    exact = quadsim.QuadSim(n, drone_cfg, only(track_cfg, 0.0), seed=1)
    noisy = quadsim.QuadSim(n, drone_cfg, only(track_cfg, 1.0, noise_velocity=0.05, noise_rates=0.02, noise_corners=0.02), seed=1)
    nominal = ref_sim.load_drone_params(CONFIGS / "drone_swift.yaml")
    state = np.tile(ref_sim.hover_state(nominal, np.array([3.0, 1.0, 5.5])), (n, 1))
    state[:, ref_sim.VEL] = [2.0, 0.0, 0.0]
    for sim in (exact, noisy):
        sim.reset()
        sim.set_state(state)
    action = np.zeros((n, 4), np.float32)
    obs_exact = exact.step(action)[0]
    obs_noisy = noisy.step(action)[0]  # same physics (nothing else randomized): the observations differ by the noise
    assert np.array_equal(exact.get_state(), noisy.get_state())
    diff = obs_noisy - obs_exact
    untouched = list(range(3, 12)) + list(range(39, 43))  # rotation matrix and previous action
    assert not np.any(diff[:, untouched])
    assert diff[:, 0:3].std() == pytest.approx(0.05, rel=0.05)
    assert diff[:, 12:15].std() == pytest.approx(0.02, rel=0.05)
    assert diff[:, 15:39].std() == pytest.approx(0.02, rel=0.05)
    assert abs(diff[:, 0:3].mean()) < 0.002
    # The noise is independent from one drone to the next.
    assert abs(np.corrcoef(diff[:, 0], diff[:, 1])[0, 1]) < 0.05


def test_the_noise_is_new_at_every_policy_step(drone_cfg, track_cfg) -> None:
    sim = quadsim.QuadSim(1, drone_cfg, only(track_cfg, 1.0, noise_velocity=0.05), seed=2)
    sim.reset()
    nominal = ref_sim.load_drone_params(CONFIGS / "drone_swift.yaml")
    sim.set_state(np.array([ref_sim.hover_state(nominal, np.array([3.0, 1.0, 5.5]))]))
    hover = np.array([[ref_sim.hover_action(nominal)[0], 0.0, 0.0, 0.0]], np.float32)
    first = sim.step(hover)[0][0, 0:3]
    second = sim.step(hover)[0][0, 0:3]
    assert not np.array_equal(first, second)


def test_the_visibility_switch_changes_only_the_corners_in_the_observation(drone_cfg, track_cfg) -> None:
    hidden = quadsim.QuadSim(32, drone_cfg, only(track_cfg, 1.0, gate_shift=0.10, gates_visible=False), seed=6)
    shown = quadsim.QuadSim(32, drone_cfg, only(track_cfg, 1.0, gate_shift=0.10, gates_visible=True), seed=6)
    obs_hidden, obs_shown = hidden.reset(), shown.reset()
    assert np.array_equal(hidden.episode_physics()[1], shown.episode_physics()[1])  # the same gates moved
    assert np.array_equal(hidden.get_state(), shown.get_state())
    other = [c for c in range(OBS_DIM) if not 15 <= c < 39]
    assert np.array_equal(obs_hidden[:, other], obs_shown[:, other])
    assert np.max(np.abs(obs_hidden[:, 15:39] - obs_shown[:, 15:39])) > 0.01


def test_moved_gates_do_not_change_the_observation_when_they_are_not_visible(drone_cfg, track_cfg) -> None:
    moved = quadsim.QuadSim(32, drone_cfg, only(track_cfg, 1.0, gate_shift=0.10, gates_visible=False), seed=6)
    plain = quadsim.QuadSim(32, drone_cfg, only(track_cfg, 0.0), seed=6)
    # The shift draws come after nothing else here, so the spawn points differ: compare the geometry instead.
    # Both place the drone at the same hand-picked state, then the corners must be those of the configured gates.
    nominal = ref_sim.load_drone_params(CONFIGS / "drone_swift.yaml")
    state = np.tile(ref_sim.hover_state(nominal, np.array([3.0, 1.0, 5.5])), (32, 1))
    for sim in (moved, plain):
        sim.reset()
        sim.set_state(state)
    action = np.zeros((32, 4), np.float32)
    assert np.array_equal(moved.step(action)[0][:, 15:39], plain.step(action)[0][:, 15:39])


# ---------------------------------------------------------------- bad configs


def test_a_negative_scale_is_refused(drone_cfg, track_cfg) -> None:
    with pytest.raises(ValueError, match="scale"):
        quadsim.QuadSim(2, drone_cfg, with_randomization(track_cfg, -1.0))


def test_a_delay_longer_than_two_policy_steps_is_refused(drone_cfg, track_cfg) -> None:
    with pytest.raises(ValueError, match="delay_max_ms"):
        quadsim.QuadSim(2, drone_cfg, with_randomization(track_cfg, 1.0, delay_max_ms=45.0))


def test_a_range_that_would_zero_the_mass_is_refused(drone_cfg, track_cfg) -> None:
    with pytest.raises(ValueError, match="mass"):
        quadsim.QuadSim(2, drone_cfg, with_randomization(track_cfg, 1.0, mass=1.0))


def test_a_section_missing_a_key_names_it(drone_cfg, track_cfg) -> None:
    cfg = copy.deepcopy(track_cfg)
    del cfg["randomization"]["noise_rates"]
    with pytest.raises(KeyError, match="noise_rates"):
        quadsim.QuadSim(2, drone_cfg, cfg)


# ---------------------------------------------------------------- evaluation and tools


def test_the_race_evaluation_says_which_physics_it_flew(drone_cfg, track_cfg) -> None:
    from helpers import CrashPolicy
    from quadrace.evaluate import evaluate_race, randomization_note, with_overrides

    plain = evaluate_race(CrashPolicy(), drone_cfg, track_cfg, episodes=6, seed=3)
    held_out = evaluate_race(CrashPolicy(), drone_cfg, with_overrides(track_cfg, ["randomization.scale=1.5"]), episodes=6, seed=3)
    assert plain["randomization_scale"] == 0.0 and randomization_note(plain) == ""
    assert held_out["randomization_scale"] == 1.5 and "1.5" in randomization_note(held_out)
    without_section = copy.deepcopy(track_cfg)
    del without_section["randomization"]
    assert evaluate_race(CrashPolicy(), drone_cfg, without_section, episodes=6, seed=3)["randomization_scale"] == 0.0


def test_a_randomized_evaluation_is_repeatable_for_the_same_seed(drone_cfg, track_cfg) -> None:
    from helpers import CrashPolicy
    from quadrace.evaluate import evaluate_race, with_overrides

    cfg = with_overrides(track_cfg, ["randomization.scale=1.0"])
    first = evaluate_race(CrashPolicy(), drone_cfg, cfg, episodes=8, seed=5)
    assert first == evaluate_race(CrashPolicy(), drone_cfg, cfg, episodes=8, seed=5)


def test_a_misspelt_randomization_override_is_an_error_not_a_silent_no_op(track_cfg) -> None:
    from quadrace.evaluate import with_overrides

    with pytest.raises(ValueError, match="scal"):
        with_overrides(track_cfg, ["randomization.scal=1.0"])


def test_the_replay_viewer_flies_randomized_physics_when_asked(drone_cfg, track_cfg) -> None:
    from helpers import GateChaser
    from quadrace import race_viz
    from quadrace.evaluate import with_overrides

    cfg = with_overrides(track_cfg, ["randomization.scale=1.0"])
    rollout = race_viz.record_race_rollout(GateChaser(drone_cfg), drone_cfg, cfg, num_drones=3, seconds=1.0, start_noise=0.0)
    nominal = race_viz.record_race_rollout(GateChaser(drone_cfg), drone_cfg, track_cfg, num_drones=3, seconds=1.0, start_noise=0.0)
    assert rollout.pos_w.shape == nominal.pos_w.shape
    assert not np.array_equal(rollout.pos_w, nominal.pos_w)  # the drawn physics (and noise) change the flight
