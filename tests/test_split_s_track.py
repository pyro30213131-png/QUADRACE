"""Milestone 6: the Split-S track (configs/track_split_s.yaml) and the Swift drone (configs/drone_swift.yaml).

The track numbers come from the Swift supplementary data (Zenodo record 7955278, CC BY 4.0); the
original file is kept out of git (data/external/), so one test compares against it only when it is
present, and the others pin the numbers in this file so they still run on CI.
"""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

import quadsim
from helpers import GateChaser
from quadrace import ref_sim
from quadrace.evaluate import evaluate_race
from test_parity import assert_parity, random_actions, random_states, run_rust

REPO_ROOT = Path(__file__).resolve().parent.parent
SPLIT_S_YAML = REPO_ROOT / "configs" / "track_split_s.yaml"
SWIFT_YAML = REPO_ROOT / "configs" / "drone_swift.yaml"
DRONE_YAML = REPO_ROOT / "configs" / "drone.yaml"
ORIGINAL_TRACK = REPO_ROOT / "data" / "external" / "track.yaml"

# Gate centres from handoff section 13 (secondhand, "for cross-checking only"), metres.
HANDOFF_CENTRES = [
    (-0.60, -0.86, 3.68),
    (9.00, 6.45, 1.05),
    (8.85, -3.80, 1.05),
    (-4.30, -5.60, 3.40),
    (-4.30, -5.60, 1.42),
    (4.50, -0.45, 1.05),
    (-1.95, 6.81, 1.05),
]
# Yaw of each gate in degrees, 2 * atan2(z, w) of the quaternions in the original track.yaml
# (read on 2026-12-15, see docs/STATUS.md "Swift data").
ORIGINAL_YAWS_DEG = [-20.0, 0.0, -130.0, -180.0, 0.0, 80.0, -150.0]


@pytest.fixture(scope="module")
def track_cfg() -> dict:
    return yaml.safe_load(SPLIT_S_YAML.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def swift_cfg() -> dict:
    return yaml.safe_load(SWIFT_YAML.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def base_cfg() -> dict:
    return yaml.safe_load(DRONE_YAML.read_text(encoding="utf-8"))


def yaw_deg(quat_wxyz: list[float]) -> float:
    w, _, _, z = quat_wxyz
    return math.degrees(2.0 * math.atan2(z, w))


# --------------------------------------------------------------------------
# The track
# --------------------------------------------------------------------------


def test_split_s_has_seven_gates_and_is_a_race_task(track_cfg: dict) -> None:
    assert track_cfg["task"] == "race"
    assert len(track_cfg["gates"]) == 7


def test_split_s_gate_centres_match_the_handoff_cross_check_list(track_cfg: dict) -> None:
    centres = [tuple(g["position"]) for g in track_cfg["gates"]]
    assert centres == HANDOFF_CENTRES


def test_split_s_orientations_are_unit_yaw_only_quaternions_with_the_original_yaws(track_cfg: dict) -> None:
    for i, gate in enumerate(track_cfg["gates"]):
        w, x, y, z = gate["orientation"]
        assert math.sqrt(w * w + x * x + y * y + z * z) == pytest.approx(1.0, abs=1e-6), f"gate {i + 1} not unit"
        assert x == 0.0 and y == 0.0, f"gate {i + 1} is not a rotation about world z"
        assert yaw_deg(gate["orientation"]) == pytest.approx(ORIGINAL_YAWS_DEG[i], abs=1e-3), f"gate {i + 1}"


def test_split_s_gates_4_and_5_are_stacked_and_face_opposite_ways(track_cfg: dict) -> None:
    gate4, gate5 = track_cfg["gates"][3], track_cfg["gates"][4]
    assert gate4["position"][:2] == gate5["position"][:2]
    assert gate4["position"][2] - gate5["position"][2] == pytest.approx(1.98)
    yaw4, yaw5 = math.radians(yaw_deg(gate4["orientation"])), math.radians(yaw_deg(gate5["orientation"]))
    normal_dot = math.cos(yaw4) * math.cos(yaw5) + math.sin(yaw4) * math.sin(yaw5)
    assert normal_dot == pytest.approx(-1.0, abs=1e-6)


def test_split_s_gate_size_is_the_authors_code_default_and_every_gate_has_it(track_cfg: dict) -> None:
    for gate in track_cfg["gates"]:
        assert gate["opening"] == 1.45
        assert gate["frame_width"] == 0.3


def test_split_s_frames_of_gates_4_and_5_overlap_by_7_cm_at_scale_1_so_the_scale_is_capped_at_1(
    track_cfg: dict,
) -> None:
    gate4, gate5 = track_cfg["gates"][3], track_cfg["gates"][4]
    separation = gate4["position"][2] - gate5["position"][2]
    scale = track_cfg["opening_scale"]
    half_opening = 0.5 * gate4["opening"] * scale
    frame = gate4["frame_width"]
    overlap = 2.0 * (half_opening + frame) - separation  # how far the two frames reach into each other
    assert scale == 1.0, "the curriculum is capped at 1.0 on this track (docs/milestone-6.md)"
    assert overlap == pytest.approx(0.07, abs=1e-9)
    # The largest scale with no frame overlap would be below 1.0: the authors' own sizes already overlap.
    largest_clear_scale = (separation / 2.0 - frame) / (0.5 * gate4["opening"])
    assert largest_clear_scale == pytest.approx(0.9517, abs=1e-4)


def test_split_s_openings_of_gates_4_and_5_do_not_overlap_so_one_crossing_cannot_pass_both(track_cfg: dict) -> None:
    gate4, gate5 = track_cfg["gates"][3], track_cfg["gates"][4]
    pass_half = 0.5 * gate4["opening"] * track_cfg["opening_scale"] - track_cfg["drone_radius"]  # h - r
    lowest_pass_height_gate4 = gate4["position"][2] - pass_half
    highest_pass_height_gate5 = gate5["position"][2] + pass_half
    assert lowest_pass_height_gate4 - highest_pass_height_gate5 == pytest.approx(0.83, abs=1e-9)


@pytest.mark.skipif(not ORIGINAL_TRACK.exists(), reason="the original track.yaml is kept out of git (data/external/)")
def test_split_s_config_matches_the_original_track_yaml_exactly(track_cfg: dict) -> None:
    original = yaml.safe_load(ORIGINAL_TRACK.read_text(encoding="utf-8"))["gates"]
    assert original["N"] == len(track_cfg["gates"])
    for i, gate in enumerate(track_cfg["gates"], start=1):
        assert gate["position"] == original[f"Gate{i}"]["position"], f"gate {i} position"
        assert gate["orientation"] == [float(v) for v in original[f"Gate{i}"]["rotation"]], f"gate {i} orientation"


def test_quadsim_loads_the_split_s_track_with_the_swift_drone(swift_cfg: dict, track_cfg: dict) -> None:
    sim = quadsim.QuadSim(4, swift_cfg, track_cfg, seed=0)
    assert sim.num_gates == 7
    obs = sim.reset(0)
    assert obs.shape == (4, 43)
    assert np.isfinite(obs).all()


def test_a_hand_written_chaser_flies_a_full_split_s_lap_from_the_start_line_at_4_m_per_s(
    swift_cfg: dict, track_cfg: dict
) -> None:
    # Proves the pass directions are right and the stacked pair can be flown; no learning involved.
    result = evaluate_race(GateChaser(swift_cfg, speed=4.0), swift_cfg, track_cfg, episodes=8, seed=3, start_noise=0.0)
    assert result["three_gates_rate"] == 1.0
    assert result["lap_completion_rate"] == 1.0


# --------------------------------------------------------------------------
# The drone
# --------------------------------------------------------------------------


def paths(cfg: dict, prefix: str = "") -> set[str]:
    found = set()
    for key, value in cfg.items():
        if isinstance(value, dict):
            found |= paths(value, f"{prefix}{key}.")
        else:
            found.add(f"{prefix}{key}")
    return found


def test_swift_drone_has_the_same_keys_as_the_figure_8_drone(swift_cfg: dict, base_cfg: dict) -> None:
    assert paths(swift_cfg) == paths(base_cfg)


def test_swift_drone_sourced_values_are_the_papers(swift_cfg: dict) -> None:
    assert swift_cfg["body"]["mass"] == 0.87  # Swift paper: 870 g
    assert swift_cfg["motors"]["thrust_max"] * 4 == pytest.approx(35.0)  # Swift paper: about 35 N in total
    assert swift_cfg["motors"]["time_constant"] == 0.0391  # Agilicious paper: 39.1 ms


def test_swift_drone_thrust_to_weight_is_the_papers_4_1(swift_cfg: dict) -> None:
    weight = swift_cfg["body"]["mass"] * swift_cfg["world"]["gravity"]
    assert 4.0 * swift_cfg["motors"]["thrust_max"] / weight == pytest.approx(4.1, abs=0.05)


def test_swift_drone_values_without_a_public_source_stay_equal_to_the_figure_8_drone(
    swift_cfg: dict, base_cfg: dict
) -> None:
    # Inertia, arm length, yaw torque coefficient, rate limits, rate gains and drag have no published
    # value; they are the handoff's approximate ones and must not drift apart without a logged decision.
    assert swift_cfg["body"]["inertia_diag"] == base_cfg["body"]["inertia_diag"]
    assert swift_cfg["body"]["arm_length"] == base_cfg["body"]["arm_length"]
    assert swift_cfg["motors"]["yaw_torque_coeff"] == base_cfg["motors"]["yaw_torque_coeff"]
    assert swift_cfg["limits"] == base_cfg["limits"]
    assert swift_cfg["controller"] == base_cfg["controller"]
    assert swift_cfg["drag"] == base_cfg["drag"]
    assert swift_cfg["timing"] == base_cfg["timing"]
    assert swift_cfg["world"] == base_cfg["world"]


def reference_run(params: ref_sim.DroneParams, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
    out = np.zeros_like(states)
    for i in range(len(states)):
        state = states[i].copy()
        for t in range(actions.shape[1]):
            state = ref_sim.policy_step(params, state, actions[i, t].astype(np.float64))
        out[i] = state
    return out


def test_rust_and_numpy_agree_to_1e_9_after_one_second_with_the_swift_drone(swift_cfg: dict) -> None:
    rng = np.random.default_rng(60)
    states = random_states(rng, 100, swift_cfg["motors"]["thrust_max"])
    actions = random_actions(rng, 100, 50)
    rust = run_rust(swift_cfg, states, actions)
    ref = reference_run(ref_sim.load_drone_params(SWIFT_YAML), states, actions)
    assert_parity(rust, ref, 1e-9)


def test_rust_and_numpy_agree_with_drag_enabled_on_the_swift_drone(swift_cfg: dict) -> None:
    cfg = {**swift_cfg, "drag": {**swift_cfg["drag"], "enabled": True}}
    rng = np.random.default_rng(61)
    states = random_states(rng, 20, cfg["motors"]["thrust_max"])
    actions = random_actions(rng, 20, 50)
    rust = run_rust(cfg, states, actions)
    ref = reference_run(replace(ref_sim.load_drone_params(SWIFT_YAML), drag_enabled=True), states, actions)
    assert_parity(rust, ref, 1e-9)


def test_hover_thrust_holds_altitude_within_1_mm_for_5_s_with_the_swift_drone(swift_cfg: dict) -> None:
    params = ref_sim.load_drone_params(SWIFT_YAML)
    start = ref_sim.hover_state(params, np.array([0.0, 0.0, 2.0]))
    sim = quadsim.QuadSim(1, swift_cfg)
    sim.set_state(start[None, :])
    hover_action = 2.0 * params.mass * params.gravity / (4.0 * swift_cfg["motors"]["thrust_max"]) - 1.0
    action = np.array([[hover_action, 0.0, 0.0, 0.0]], dtype=np.float32)
    worst = 0.0
    for _ in range(5 * 50):
        sim.step_physics(action)
        worst = max(worst, abs(sim.get_state()[0, 2] - 2.0))
    assert worst < 1e-3
