"""Milestone 4: tests for the racing task of `quadsim.QuadSim` (gates, observation, reward, episode
ends, resets, the reset()/step() interface of handoff section 5).

The gate rules, the 43-value observation, the reward and the episode ends are recomputed here in
NumPy, straight from the text of handoff section 8, on top of the NumPy reference simulator
(`ref_sim`). `test_the_rust_race_step_matches_the_numpy_reference` then drives the Rust simulator
and the NumPy code with the same states and actions and compares everything, so these tests do not
just repeat the Rust code. The crossing logic here is written differently on purpose (gate-frame
coordinates by a full matrix product, an explicit segment-plane intersection).
"""

import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

import quadsim
from quadrace import ref_sim
from quadrace.ref_sim import POS, QUAT, RATES, STATE_SIZE, THRUST, VEL

REPO_ROOT = Path(__file__).resolve().parent.parent
OBS_DIM = 43


@pytest.fixture(scope="module")
def drone_cfg() -> dict:
    with open(REPO_ROOT / "configs" / "drone.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="module")
def track_cfg() -> dict:
    with open(REPO_ROOT / "configs" / "track_fig8.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="module")
def params() -> ref_sim.DroneParams:
    return ref_sim.load_drone_params(REPO_ROOT / "configs" / "drone.yaml")


def make_sim(drone_cfg: dict, track_cfg: dict, n: int = 8, seed: int = 1, **kwargs) -> quadsim.QuadSim:
    return quadsim.QuadSim(n, drone_cfg, track_cfg, seed=seed, **kwargs)


# --------------------------------------------------------------------------
# The rules of handoff section 8, in NumPy
# --------------------------------------------------------------------------


class RefTrack:
    """The gates of a track config and the rules around them, written from the handoff text."""

    def __init__(self, cfg: dict) -> None:
        gates = cfg["gates"]
        self.count = len(gates)
        self.centres = np.array([g["position"] for g in gates], dtype=np.float64)
        self.rotations = np.array(
            [ref_sim.quat_to_rotation_matrix(np.array(g["orientation"], dtype=np.float64)) for g in gates]
        )  # gate frame to world; columns are the gate's x (pass direction), y (left), z (up)
        self.openings = np.array([g["opening"] for g in gates], dtype=np.float64)
        self.frames = np.array([g["frame_width"] for g in gates], dtype=np.float64)
        self.scale = float(cfg["opening_scale"])
        self.radius = float(cfg["drone_radius"])
        self.min_altitude = cfg["termination"]["min_altitude"]
        self.max_altitude = cfg["termination"]["max_altitude"]
        margin = cfg["termination"]["bounds_margin"]
        self.xy_low = self.centres[:, :2].min(axis=0) - margin
        self.xy_high = self.centres[:, :2].max(axis=0) + margin

    def half_opening(self, g: int) -> float:
        return 0.5 * self.openings[g] * self.scale

    def corners_w(self, g: int) -> np.ndarray:
        """Opening corners, top-left, top-right, bottom-right, bottom-left as seen while approaching."""
        h = self.half_opening(g)
        local = np.array([[0, h, h], [0, -h, h], [0, -h, -h], [0, h, -h]], dtype=np.float64)
        return self.centres[g] + local @ self.rotations[g].T

    def event(self, g: int, is_target: bool, p0: np.ndarray, p1: np.ndarray) -> str:
        """What flying the straight segment p0 -> p1 does to gate g: none, pass, frame or missed."""
        a = self.rotations[g].T @ (p0 - self.centres[g])  # gate-frame coordinates of both ends
        b = self.rotations[g].T @ (p1 - self.centres[g])
        forward = a[0] < 0.0 <= b[0]
        backward = a[0] > 0.0 >= b[0]
        if not (forward or backward):
            return "none"
        crossing = a + (b - a) * (a[0] / (a[0] - b[0]))  # where the segment meets the plane x = 0
        m = max(abs(crossing[1]), abs(crossing[2]))
        h, w, r = self.half_opening(g), self.frames[g], self.radius
        if m <= h - r:
            return "pass" if (is_target and forward) else "none"
        if m <= h + w + r:
            return "frame"
        if is_target and forward and m <= 2.0 * (2.0 * h + 2.0 * w):
            return "missed"
        return "none"

    def observation(self, state: np.ndarray, target: int, prev_action: np.ndarray) -> np.ndarray:
        """The 43-value observation, everything relative to the drone, in the body frame."""
        rot = ref_sim.quat_to_rotation_matrix(state[QUAT])  # body to world
        parts = [rot.T @ state[VEL], rot.reshape(9), state[RATES]]
        for g in (target, (target + 1) % self.count):
            for corner in self.corners_w(g):
                parts.append(rot.T @ (corner - state[POS]))
        parts.append(prev_action)
        return np.concatenate(parts).astype(np.float32)


def reference_step(
    params: ref_sim.DroneParams,
    track: RefTrack,
    reward_cfg: dict,
    state: np.ndarray,
    target: int,
    prev_action: np.ndarray,
    action: np.ndarray,
) -> dict:
    """One policy step of the racing task in NumPy: ten reference substeps, the gate test after each,
    then the end-of-step checks, the reward and the observation (handoff section 8)."""
    action = np.clip(action.astype(np.float64), -1.0, 1.0)
    thrust_cmd, omega_cmd_b = ref_sim.action_to_commands(params, action)
    dt = 1.0 / params.physics_hz
    start_pos = state[POS].copy()
    passed = 0
    ending = None  # (cause code, gate)
    for _ in range(ref_sim.substeps_per_action(params)):
        before = state[POS].copy()
        state = ref_sim.physics_substep(params, state, thrust_cmd, omega_cmd_b, dt)
        current_target = target
        for g in range(track.count):
            event = track.event(g, g == current_target, before, state[POS])
            if event == "pass":
                passed += 1
                target = (current_target + 1) % track.count
            elif event == "frame" and ending is None:
                ending = (1, g)
            elif event == "missed" and ending is None:
                ending = (2, g)
        if ending is not None:
            break
    pos = state[POS]
    if ending is None:
        if pos[2] < track.min_altitude:
            ending = (3, target)
        elif pos[2] > track.max_altitude or np.any(pos[:2] < track.xy_low) or np.any(pos[:2] > track.xy_high):
            ending = (4, target)
    centre = track.centres[target]
    terms = np.array(
        [
            reward_cfg["progress"] * (np.linalg.norm(start_pos - centre) - np.linalg.norm(pos - centre)),
            reward_cfg["gate"] * passed,
            -reward_cfg["body_rate"] * float(state[RATES] @ state[RATES]),
            -reward_cfg["action_change"] * float(np.sum((action - prev_action) ** 2)),
            -reward_cfg["crash"] if ending is not None else 0.0,
        ]
    )
    return {
        "state": state,
        "target": target,
        "passed": passed,
        "ending": ending,
        "terms": terms,
        "obs": track.observation(state, target, action),
        "action": action,
    }


# --------------------------------------------------------------------------
# The track file
# --------------------------------------------------------------------------


def test_the_figure_8_gates_follow_the_handoff_formula(track_cfg: dict) -> None:
    gates = track_cfg["gates"]
    assert len(gates) == 8
    for k, gate in enumerate(gates):
        s = np.pi / 8 + k * np.pi / 4
        assert np.allclose(gate["position"], [8 * np.sin(s), 4 * np.sin(2 * s), 2.0], atol=1e-8)
        # The gate's pass direction (its x axis in the world frame) is the curve's tangent.
        pass_direction = ref_sim.quat_to_rotation_matrix(np.array(gate["orientation"]))[:, 0]
        tangent = np.array([8 * np.cos(s), 8 * np.cos(2 * s), 0.0])
        assert np.allclose(pass_direction, tangent / np.linalg.norm(tangent), atol=1e-8)
        assert gate["opening"] == 1.0 and gate["frame_width"] == 0.15
        assert abs(np.linalg.norm(gate["orientation"]) - 1.0) < 1e-8


def test_the_starting_values_are_the_handoff_values(track_cfg: dict) -> None:
    assert track_cfg["task"] == "race"
    assert track_cfg["drone_radius"] == 0.15
    assert track_cfg["opening_scale"] == 2.0  # milestone 4 starts at 2.0x openings
    assert track_cfg["episode"] == {"max_seconds": 30.0, "no_gate_seconds": 6.0}
    assert track_cfg["termination"] == {"min_altitude": 0.1, "max_altitude": 8.0, "bounds_margin": 5.0}
    assert track_cfg["reward"] == {"progress": 1.0, "gate": 2.5, "body_rate": 0.0002, "action_change": 0.002, "crash": 5.0}
    reset = track_cfg["reset"]
    assert (reset["min_fraction"], reset["max_fraction"]) == (0.1, 0.6)
    assert (reset["position_noise"], reset["yaw_noise"], reset["max_tilt"], reset["max_speed"]) == (0.5, 0.3, 0.2, 8.0)
    assert reset["start_line_distance"] == 3.0
    assert reset["start_line_fraction"] == 0.0  # the handoff's training starts, unmixed


# --------------------------------------------------------------------------
# The reset() / step() interface
# --------------------------------------------------------------------------


def test_the_race_task_reports_its_shape_and_names(drone_cfg: dict, track_cfg: dict) -> None:
    sim = make_sim(drone_cfg, track_cfg)
    assert sim.task == "race" and sim.obs_dim == OBS_DIM and sim.num_gates == 8
    assert sim.reward_term_names == ["progress", "gate_bonus", "rate_penalty", "action_penalty", "crash"]


def test_reset_and_step_return_the_documented_arrays(drone_cfg: dict, track_cfg: dict) -> None:
    sim = make_sim(drone_cfg, track_cfg, n=5)
    obs = sim.reset(seed=3)
    assert obs.shape == (5, OBS_DIM) and obs.dtype == np.float32 and np.isfinite(obs).all()
    obs, reward, terminated, truncated, final_obs, info = sim.step(np.zeros((5, 4), np.float32))
    assert obs.shape == final_obs.shape == (5, OBS_DIM) and obs.dtype == final_obs.dtype == np.float32
    assert reward.shape == terminated.shape == truncated.shape == (5,)
    assert reward.dtype == np.float32 and terminated.dtype == truncated.dtype == np.bool_
    assert info["reward_terms"].shape == (5, 5) and info["reward_terms"].dtype == np.float32
    for key in ("termination_cause", "gates_passed", "gate_index"):
        assert info[key].shape == (5,) and info[key].dtype == np.uint8
    assert np.allclose(info["reward_terms"].sum(axis=1), reward, atol=1e-5)


def test_the_first_observation_matches_the_numpy_observation(drone_cfg: dict, track_cfg: dict) -> None:
    # After a reset the drone has a random state and gate; rebuild the observation from get_state()
    # for each possible target gate and check that one of them matches (the target is not exposed).
    track = RefTrack(track_cfg)
    sim = make_sim(drone_cfg, track_cfg, n=16)
    obs = sim.reset(seed=11)
    states = sim.get_state()
    for i in range(16):
        candidates = [np.abs(track.observation(states[i], g, np.zeros(4)) - obs[i]).max() for g in range(8)]
        assert min(candidates) < 1e-4, f"env {i}: no target gate reproduces the observation ({min(candidates)})"


def test_the_same_seed_gives_the_same_episodes_and_another_seed_does_not(drone_cfg: dict, track_cfg: dict) -> None:
    first = make_sim(drone_cfg, track_cfg, n=6, seed=5).reset(seed=7)
    again = make_sim(drone_cfg, track_cfg, n=6, seed=99).reset(seed=7)  # reset(seed) overrides the constructor seed
    other = make_sim(drone_cfg, track_cfg, n=6, seed=5).reset(seed=8)
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


@pytest.mark.parametrize("threads", [1, 2, 8])
def test_race_results_do_not_depend_on_the_thread_count(drone_cfg: dict, track_cfg: dict, threads: int) -> None:
    def run(num_threads: int) -> list[np.ndarray]:
        sim = make_sim(drone_cfg, track_cfg, n=48, seed=4, num_threads=num_threads)
        rng = np.random.default_rng(0)
        obs = sim.reset(seed=4)
        record = [obs]
        for _ in range(150):  # long enough for many crashes, so the random resets are exercised
            action = rng.uniform(-1, 1, size=(48, 4)).astype(np.float32)
            obs, reward, terminated, truncated, final_obs, info = sim.step(action)
            record += [obs, reward, terminated, truncated, final_obs, info["reward_terms"], info["termination_cause"]]
            record += [info["gates_passed"], info["gate_index"]]
        return record

    reference, other = run(1), run(threads)
    assert all(np.array_equal(a, b) for a, b in zip(reference, other, strict=True))


def test_set_state_takes_target_gates_and_checks_them(drone_cfg: dict, track_cfg: dict, params: ref_sim.DroneParams) -> None:
    sim = make_sim(drone_cfg, track_cfg, n=3)
    states = np.tile(ref_sim.hover_state(params, np.array([0.0, 0.0, 2.0])), (3, 1))
    sim.set_state(states, target_gates=np.array([0, 3, 7]))
    # Gate k's first corner is far from the origin in a different direction for each target gate:
    # the observation after one step shows that the target is the one requested.
    track = RefTrack(track_cfg)
    hover = np.tile(ref_sim.hover_action(params).astype(np.float32), (3, 1))
    obs = sim.step(hover)[0]
    after = sim.get_state()
    for i, gate in enumerate([0, 3, 7]):
        assert np.abs(track.observation(after[i], gate, hover[i]) - obs[i]).max() < 1e-4
    with pytest.raises(ValueError, match="num_envs"):
        sim.set_state(states, target_gates=np.array([0, 1]))
    with pytest.raises(ValueError, match="8 gates"):
        sim.set_state(states, target_gates=np.array([0, 1, 8]))
    with pytest.raises(ValueError, match="0 to 255"):
        sim.set_state(states, target_gates=np.array([0, 1, -1]))
    with pytest.raises(TypeError):
        sim.set_state(states, target_gates=np.array([0.0, 1.0, 2.0]))


def test_target_gates_are_refused_for_hover_and_for_physics_only(drone_cfg: dict, params: ref_sim.DroneParams) -> None:
    with open(REPO_ROOT / "configs" / "task_hover.yaml", encoding="utf-8") as f:
        hover_cfg = yaml.safe_load(f)
    states = np.tile(ref_sim.hover_state(params, np.array([0.0, 0.0, 2.0])), (2, 1))
    for sim in (quadsim.QuadSim(2, drone_cfg, hover_cfg), quadsim.QuadSim(2, drone_cfg)):
        with pytest.raises(ValueError, match="race task"):
            sim.set_state(states, target_gates=np.array([0, 0]))


def test_hover_info_has_the_gate_fields_as_zeros(drone_cfg: dict) -> None:
    with open(REPO_ROOT / "configs" / "task_hover.yaml", encoding="utf-8") as f:
        hover_cfg = yaml.safe_load(f)
    sim = quadsim.QuadSim(4, drone_cfg, hover_cfg)
    sim.reset(seed=0)
    info = sim.step(np.zeros((4, 4), np.float32))[5]
    assert not info["gates_passed"].any() and not info["gate_index"].any()


# --------------------------------------------------------------------------
# Bad configs fail with a message, not a panic
# --------------------------------------------------------------------------


def broken(track_cfg: dict, change) -> dict:
    cfg = copy.deepcopy(track_cfg)
    change(cfg)
    return cfg


@pytest.mark.parametrize(
    ("change", "error", "match"),
    [
        (lambda c: c.update(task="drift"), ValueError, "unknown"),
        (lambda c: c.update(gates=[]), ValueError, "at least one gate"),
        (lambda c: c.update(gates="none"), TypeError, "list"),
        (lambda c: c["gates"].append(5), TypeError, r"gates\[8\] must be a dict"),
        (lambda c: c["gates"][2].pop("orientation"), KeyError, r"gates\[2\] is missing 'orientation'"),
        (lambda c: c["gates"][1].update(position=[1.0, 2.0]), TypeError, r"gates\[1\]\.position"),
        (lambda c: c["gates"][1].update(orientation=[1.0, 0.0, 0.0]), TypeError, r"gates\[1\]\.orientation"),
        (lambda c: c["gates"][0].update(orientation=[0.0, 0.0, 0.0, 0.0]), ValueError, "quaternion"),
        (lambda c: c["gates"][0].update(opening=-1.0), ValueError, "opening"),
        (lambda c: c.update(opening_scale=0.2), ValueError, "too small"),
        (lambda c: c["reset"].update(start="anywhere"), ValueError, "reset.start"),
        (lambda c: c["reset"].update(min_fraction=0.9), ValueError, "min_fraction"),
        (lambda c: c["reset"].update(start_line_fraction=1.5), ValueError, "start_line_fraction"),
        (lambda c: c["reset"].pop("start_line_fraction"), KeyError, "start_line_fraction"),
        (lambda c: c["episode"].update(max_seconds=0.0), ValueError, "max_seconds"),
        (lambda c: c["termination"].pop("bounds_margin"), KeyError, "bounds_margin"),
        (lambda c: c.pop("drone_radius"), KeyError, "drone_radius"),
        (lambda c: c["reward"].update(gate="lots"), TypeError, "reward.gate"),
    ],
)
def test_a_bad_track_config_raises_a_python_error(drone_cfg: dict, track_cfg: dict, change, error, match: str) -> None:
    with pytest.raises(error, match=match):
        quadsim.QuadSim(2, drone_cfg, broken(track_cfg, change))


# --------------------------------------------------------------------------
# Resets
# --------------------------------------------------------------------------


def test_evaluation_episodes_start_at_rest_three_metres_before_gate_zero(drone_cfg: dict, track_cfg: dict) -> None:
    cfg = broken(track_cfg, lambda c: c["reset"].update(start="start_line"))
    track = RefTrack(cfg)
    sim = make_sim(drone_cfg, cfg, n=4)
    sim.reset(seed=0)
    states = sim.get_state()
    pass_direction = track.rotations[0][:, 0]
    for state in states:
        assert np.allclose(state[POS], track.centres[0] - 3.0 * pass_direction, atol=1e-12)
        assert np.allclose(state[VEL], 0.0) and np.allclose(state[RATES], 0.0)
        # Level, facing the way the gate faces.
        body_x = ref_sim.rotate_body_to_world(state[QUAT], np.array([1.0, 0.0, 0.0]))
        assert np.allclose(body_x, [pass_direction[0], pass_direction[1], 0.0] / np.linalg.norm(pass_direction[:2]), atol=1e-12)
        assert np.allclose(ref_sim.rotate_body_to_world(state[QUAT], np.array([0.0, 0.0, 1.0])), [0, 0, 1], atol=1e-12)


def test_after_a_crash_an_evaluation_episode_restarts_at_the_start_line(drone_cfg: dict, track_cfg: dict, params: ref_sim.DroneParams) -> None:
    cfg = broken(track_cfg, lambda c: c["reset"].update(start="start_line"))
    sim = make_sim(drone_cfg, cfg, n=2)
    sim.reset(seed=0)
    start = sim.get_state()[:, POS].copy()
    for _ in range(100):
        _, _, terminated, _, _, info = sim.step(np.tile(np.array([-1.0, 0, 0, 0], np.float32), (2, 1)))  # motors off
        if terminated.all():
            break
    assert terminated.all() and (info["termination_cause"] == 3).all()
    assert np.allclose(sim.get_state()[:, POS], start, atol=1e-12)


def test_training_resets_can_mix_in_start_line_starts(drone_cfg: dict, track_cfg: dict) -> None:
    track = RefTrack(track_cfg)
    start = track.centres[0] - 3.0 * track.rotations[0][:, 0]
    # All of them: every training reset is the start line (the mode is still random_gate).
    all_line = broken(track_cfg, lambda c: c["reset"].update(start_line_fraction=1.0))
    sim = make_sim(drone_cfg, all_line, n=20)
    sim.reset(seed=1)
    states = sim.get_state()
    assert np.allclose(states[:, POS], start, atol=1e-12) and np.allclose(states[:, VEL], 0.0)
    # Half: about half of the starts are the start line, the rest are the usual random ones.
    half = broken(track_cfg, lambda c: c["reset"].update(start_line_fraction=0.5))
    sim = make_sim(drone_cfg, half, n=2000)
    sim.reset(seed=2)
    at_line = np.isclose(sim.get_state()[:, POS], start, atol=1e-9).all(axis=1)
    assert 0.45 < at_line.mean() < 0.55
    # None (the file's value): not one of them is.
    sim = make_sim(drone_cfg, track_cfg, n=2000)
    sim.reset(seed=2)
    assert not np.isclose(sim.get_state()[:, POS], start, atol=1e-9).all(axis=1).any()


def test_training_episodes_start_between_gates_heading_for_the_target_gate(drone_cfg: dict, track_cfg: dict) -> None:
    track = RefTrack(track_cfg)
    sim = make_sim(drone_cfg, track_cfg, n=400)
    obs = sim.reset(seed=2)
    states = sim.get_state()
    for i in range(400):
        # Which gate is the target? The one whose observation reproduces the first observation.
        errors = [np.abs(track.observation(states[i], g, np.zeros(4)) - obs[i]).max() for g in range(8)]
        target = int(np.argmin(errors))
        assert min(errors) < 1e-4
        previous = (target - 1) % 8
        near = track.centres[previous] + 0.1 * (track.centres[target] - track.centres[previous])
        far = track.centres[previous] + 0.6 * (track.centres[target] - track.centres[previous])
        axis = far - near
        t = np.clip((states[i, POS] - near) @ axis / (axis @ axis), 0.0, 1.0)
        assert np.linalg.norm(states[i, POS] - (near + t * axis)) <= 0.5 + 1e-9
        assert np.linalg.norm(states[i, VEL]) <= 8.0 + 1e-9
        to_gate = track.centres[target] - states[i, POS]
        if np.linalg.norm(states[i, VEL]) > 1e-6:
            # Moving toward the gate, within the position noise's effect on the direction
            # (the velocity points from the spawn point before the noise, up to 0.5 m away).
            cosine = states[i, VEL] @ to_gate / (np.linalg.norm(states[i, VEL]) * np.linalg.norm(to_gate))
            assert cosine > 0.9
        assert (np.abs(states[i, RATES]) == 0.0).all()
        assert np.allclose(states[i, THRUST], 0.75 * 9.81 / 4)


# --------------------------------------------------------------------------
# The Rust race step against the NumPy rules
# --------------------------------------------------------------------------


def gate_scenarios(
    track: RefTrack, rng: np.random.Generator, params: ref_sim.DroneParams, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """n states, each just before (or, for some, just after) a gate and flying at it fast, with a sideways
    offset that is sometimes inside the opening, sometimes in the frame, sometimes beside the gate.
    Returns the states and the target gate of each."""
    states = np.zeros((n, STATE_SIZE))
    targets = np.zeros(n, dtype=np.int64)
    for i in range(n):
        g = int(rng.integers(track.count))
        speed = rng.uniform(3.0, 14.0)
        backwards = rng.random() < 0.15
        # Distance from the gate plane: close enough that most scenarios cross it during the step.
        along = rng.uniform(0.01, 1.1 * speed * 0.02) * (1.0 if backwards else -1.0)
        # At 2.0x openings: pass up to 0.85 m off the centre line, frame to 1.30 m, missed gate to 4.6 m.
        local = np.array([along, rng.normal(0.0, 0.9), rng.normal(0.0, 0.9)])
        direction_g = np.array([1.0, rng.normal(0.0, 0.1), rng.normal(0.0, 0.1)])
        direction_g /= np.linalg.norm(direction_g)
        sign = -1.0 if backwards else 1.0
        states[i, POS] = track.centres[g] + track.rotations[g] @ local
        states[i, VEL] = sign * speed * (track.rotations[g] @ direction_g)
        # Facing the gate, with a small random tilt.
        gate_quat = ref_sim.quat_normalize(np.array(track_quat(track, g)))
        angle, axis = rng.uniform(0.0, 0.3), rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        tilt = np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * axis])
        states[i, QUAT] = ref_sim.quat_normalize(ref_sim.quat_multiply(gate_quat, tilt))
        states[i, THRUST] = params.mass * params.gravity / 4.0
        targets[i] = g if rng.random() < 0.7 else int(rng.integers(track.count))
    return states, targets


def track_quat(track: RefTrack, g: int) -> list[float]:
    """The gate's quaternion, recovered from its rotation matrix (yaw-only gates in the figure-8)."""
    rot = track.rotations[g]
    yaw = np.arctan2(rot[1, 0], rot[0, 0])
    return [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]


def test_the_rust_race_step_matches_the_numpy_reference(drone_cfg: dict, track_cfg: dict, params: ref_sim.DroneParams) -> None:
    track = RefTrack(track_cfg)
    rng = np.random.default_rng(2024)
    n, steps = 400, 6
    states, targets = gate_scenarios(track, rng, params, n)
    sim = make_sim(drone_cfg, track_cfg, n=n)
    sim.set_state(states, target_gates=targets)

    active = np.ones(n, dtype=bool)  # scenarios still running: Rust restarts an episode that ends
    prev_action = np.zeros((n, 4))
    ref_states, ref_targets = states.copy(), targets.copy()
    tally = {"pass": 0, "frame": 0, "missed": 0, "ground": 0, "bounds": 0, "steps_checked": 0}
    hover = ref_sim.hover_action(params)

    for _ in range(steps):
        actions = np.clip(hover + rng.normal(0.0, 0.25, size=(n, 4)), -1.0, 1.0).astype(np.float32)
        obs, reward, terminated, truncated, final_obs, info = sim.step(actions)
        rust_states = sim.get_state()
        for i in np.flatnonzero(active):
            ref = reference_step(params, track, track_cfg["reward"], ref_states[i], int(ref_targets[i]), prev_action[i], actions[i])
            label = f"env {i}"
            assert not truncated[i], label
            assert bool(terminated[i]) == (ref["ending"] is not None), label
            assert int(info["gates_passed"][i]) == ref["passed"], label
            assert np.allclose(info["reward_terms"][i], ref["terms"], atol=2e-5), f"{label}: {info['reward_terms'][i]} vs {ref['terms']}"
            assert abs(reward[i] - ref["terms"].sum()) < 2e-5, label
            if ref["ending"] is not None:
                cause, gate = ref["ending"]
                assert int(info["termination_cause"][i]) == cause and int(info["gate_index"][i]) == gate, label
                assert np.abs(final_obs[i] - ref["obs"]).max() < 2e-4, label
                tally[{1: "frame", 2: "missed", 3: "ground", 4: "bounds"}[cause]] += 1
                active[i] = False  # Rust has restarted this environment
            else:
                assert int(info["termination_cause"][i]) == 0, label
                assert int(info["gate_index"][i]) == ref["target"], label
                assert np.abs(rust_states[i, POS] - ref["state"][POS]).max() < 1e-9, label
                assert np.abs(rust_states[i, VEL] - ref["state"][VEL]).max() < 1e-8, label
                assert np.abs(rust_states[i, QUAT] - ref["state"][QUAT]).max() < 1e-9, label
                assert np.abs(obs[i] - ref["obs"]).max() < 2e-4, label
            tally["pass"] += ref["passed"]
            tally["steps_checked"] += 1
            ref_states[i], ref_targets[i], prev_action[i] = ref["state"], ref["target"], ref["action"]

    # The scenarios must actually have exercised the rules, or this test proves nothing.
    assert tally["pass"] >= 60, tally
    assert tally["frame"] >= 30, tally
    assert tally["missed"] >= 15, tally
    assert tally["steps_checked"] >= 800, tally


def test_a_gate_is_only_counted_when_flown_the_right_way_and_in_order(drone_cfg: dict, track_cfg: dict, params: ref_sim.DroneParams) -> None:
    # Three drones, all 0.1 m before gate 0's plane and heading through its centre at 8 m/s:
    #   0: target gate 0 (counts),   1: target gate 4 (flying through a gate that is not the target),
    #   2: facing the wrong way round, i.e. starting behind the gate... flies backwards through it.
    track = RefTrack(track_cfg)
    normal = track.rotations[0][:, 0]
    states = np.tile(ref_sim.hover_state(params, np.zeros(3)), (3, 1))
    states[0, POS] = states[1, POS] = track.centres[0] - 0.1 * normal
    states[0, VEL] = states[1, VEL] = 8.0 * normal
    states[2, POS] = track.centres[0] + 0.1 * normal
    states[2, VEL] = -8.0 * normal
    for row in states:
        yaw = np.arctan2(normal[1], normal[0])
        row[QUAT] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    sim = make_sim(drone_cfg, track_cfg, n=3)
    sim.set_state(states, target_gates=np.array([0, 4, 0]))
    hover = np.tile(ref_sim.hover_action(params).astype(np.float32), (3, 1))
    _, _, terminated, _, _, info = sim.step(hover)
    assert info["gates_passed"].tolist() == [1, 0, 0]
    assert not terminated.any()
