"""The waypoint baseline: a hand-written controller that flies gate to gate (milestone 8, built early).

No learning. It reads the same 43-value observation as the policy and returns the same 4-value action,
through the same nominal action mapping, so it flies the same simulator under the same rules (including
randomized physics, command delay and observation noise) and is scored by the same evaluation.

How it works, in three stages (a "cascaded" controller):

1. Aim. The target is the middle of the next gate's opening (the average of its four corners, which the
   observation gives in the body frame). The wanted velocity points at it and has a fixed length, `speed`.
2. Velocity to acceleration. A P-law on the velocity error, `kv * (wanted - actual)`, plus gravity, gives the
   acceleration the drone should have. Its length sets the collective thrust (mass times the part of it that
   lies along the drone's thrust axis); its direction is the thrust axis to aim for.
3. Attitude to body rates. A P-term on the tilt between the drone's thrust axis and the wanted one gives the
   roll and pitch rate commands. Yaw is not commanded. The rate controller inside the simulator does the rest.

It knows only the nominal drone (mass, thrust limit, rate limits from the config). It is not told the drawn
mass or motor strength, so, like the policy, it has no way to compensate for a weak drone except through the
velocity feedback. The speed is fixed and low on purpose: the baseline shows what a simple controller can do
and a trained policy is expected to be at least twice as fast.

Run it:  python -m quadrace.baseline --task configs/track_split_s.yaml --drone configs/drone_swift.yaml --speed 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from quadrace.evaluate import evaluate_race, format_thrust_quartiles, with_overrides

REPO_ROOT = Path(__file__).resolve().parents[2]


class WaypointBaseline:
    """The controller described in the module comment. It has the same `act` method as a trained policy.

    `speed` is the fixed flying speed in m/s, `kv` the velocity gain (1/s) and `k_att` the attitude gain (1/s).
    `aim_left` aims that many metres to the gate's left of the centre (used by tests to find how wide a gate must be).
    """

    def __init__(
        self, drone_cfg: dict, speed: float = 4.0, kv: float = 4.0, k_att: float = 8.0, aim_left: float = 0.0
    ) -> None:
        self.speed, self.kv, self.k_att, self.aim_left = speed, kv, k_att, aim_left
        self.mass, self.gravity = drone_cfg["body"]["mass"], drone_cfg["world"]["gravity"]
        self.thrust_max = drone_cfg["motors"]["thrust_max"]
        self.max_rates = np.array(drone_cfg["limits"]["max_rates"])

    def act(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        n = len(obs)
        vel_b, rot = obs[:, 0:3], obs[:, 3:12].reshape(n, 3, 3)
        corners_b = obs[:, 15:27].reshape(n, 4, 3)  # top-left, top-right, bottom-right, bottom-left
        centre_b = corners_b.mean(axis=1)  # the next gate's centre, body frame
        left_b = corners_b[:, 0] - corners_b[:, 1]  # top-left minus top-right: along the gate's left axis
        centre_b = centre_b + self.aim_left * left_b / np.linalg.norm(left_b, axis=1, keepdims=True)
        centre_w = np.einsum("nij,nj->ni", rot, centre_b)  # the same vector in the world frame
        vel_w = np.einsum("nij,nj->ni", rot, vel_b)
        wanted_vel = centre_w / np.linalg.norm(centre_w, axis=1, keepdims=True) * self.speed
        wanted_accel = self.kv * (wanted_vel - vel_w) + np.array([0.0, 0.0, self.gravity])
        thrust = np.maximum(self.mass * np.sum(wanted_accel * rot[:, :, 2], axis=1), 0.0)
        wanted_axis_w = wanted_accel / np.linalg.norm(wanted_accel, axis=1, keepdims=True)
        wanted_axis_b = np.einsum("nji,nj->ni", rot, wanted_axis_w)  # the thrust axis to aim for, body frame
        rate_cmd = np.stack([-wanted_axis_b[:, 1], wanted_axis_b[:, 0], np.zeros(n)], axis=1) * self.k_att
        action = np.zeros((n, 4), np.float32)
        action[:, 0] = 2.0 * thrust / (4.0 * self.thrust_max) - 1.0  # the nominal action mapping
        action[:, 1:] = rate_cmd / self.max_rates
        return np.clip(action, -1.0, 1.0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fly the waypoint baseline and score it like a policy")
    parser.add_argument("--drone", type=Path, default=REPO_ROOT / "configs" / "drone.yaml")
    parser.add_argument("--task", type=Path, default=REPO_ROOT / "configs" / "track_fig8.yaml")
    parser.add_argument("--speed", type=float, default=4.0, help="the fixed flying speed, m/s")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--start", choices=("start_line", "random_gate"), default="start_line")
    parser.add_argument("--start-noise", type=float, default=0.1)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="replace a value of the task file, e.g. randomization.scale=1.0; repeatable")
    parser.add_argument("--out", type=Path, default=None, help="also write the result as JSON here")
    args = parser.parse_args()

    drone_cfg = yaml.safe_load(args.drone.read_text(encoding="utf-8"))
    track_cfg = with_overrides(yaml.safe_load(args.task.read_text(encoding="utf-8")), args.overrides)
    baseline = WaypointBaseline(drone_cfg, speed=args.speed)
    result = evaluate_race(baseline, drone_cfg, track_cfg, args.episodes, args.seed, args.start, args.start_noise)
    result["baseline_speed_m_per_s"] = args.speed

    print(f"waypoint baseline at {args.speed:g} m/s, {result['episodes']} episodes from "
          f"{'the start line' if result['start'] == 'start_line' else 'random training starts'}, seed {result['seed']}, "
          f"randomization scale {result['randomization_scale']:g}")
    print(f"  3 gates in a row: {result['three_gates_rate']:.1%}")
    if result["lap_completion_rate"] is not None:
        line = f"  laps completed: {result['lap_completion_rate']:.1%}"
        if result["lap_time_s"]:
            line += f", best lap {result['lap_time_s']['best']:.2f} s, mean {result['lap_time_s']['mean']:.2f} s"
        print(line)
    print(f"  peak speed: mean {result['peak_speed_m_per_s']['mean']:.1f} m/s, max {result['peak_speed_m_per_s']['max']:.1f} m/s")
    print(f"  episodes ended by: {result['ended_by']}")
    for line in format_thrust_quartiles(result):
        print(line)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"  saved {args.out}")


if __name__ == "__main__":
    main()
