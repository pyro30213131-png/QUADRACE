"""Monitoring for the racing task (handoff section 9, "Live monitoring during training").

`ppo.train` already logs, every update, the mean of each reward term separately and the share of
episodes ending for each cause. `RaceMonitor` adds what only a racing run needs, to catch the
exploits the handoff lists (circling near a gate, oscillating at the gate plane, hovering to avoid the
crash penalty, hugging the floor or the boundary):

- gates passed per episode, and the share of episodes that passed at least a lap's worth of gates;
- crashes by gate: which gate each crash, missed gate, ground hit or exit happened at;
- speed and altitude of the drones, as scalars and as TensorBoard histograms.

A run is suspect when reward rises while the gate numbers stay flat, when one reward term supplies
most of the return, or when most episodes end by timeout with no gates passed.

Nothing here touches the simulator's speed: it reads the `info` arrays of each step and, once per
update, the state of the drones.
"""

from __future__ import annotations

import numpy as np

from quadrace.vec_env import QuadVecEnv

# Termination causes that count as a crash for "crashes by gate": frame hit, missed gate, ground, out of bounds.
CRASH_CAUSES = (1, 2, 3, 4)


class RaceMonitor:
    """Tallies racing statistics over the steps of one PPO update.

    Call `observe(info, done)` after every environment step, and `finish_update()` once at the end
    of the update to get the numbers and start a fresh tally.
    """

    def __init__(self, env: QuadVecEnv) -> None:
        if env.sim.task != "race":
            raise ValueError(f"RaceMonitor needs a race task, got {env.sim.task!r}")
        self.env = env
        self.num_gates = int(env.sim.num_gates)
        # Gates passed so far in each environment's current episode. It runs across updates,
        # because an episode can span two of them.
        self._episode_gates = np.zeros(env.num_envs, dtype=np.int64)
        self._reset_tally()

    def _reset_tally(self) -> None:
        self._finished_gates: list[np.ndarray] = []  # gates passed, of episodes that finished
        self._crashes_by_gate = np.zeros(self.num_gates, dtype=np.int64)
        self._finished = 0

    def observe(self, info: dict[str, np.ndarray], done: np.ndarray) -> None:
        """Record one step: `info` is the simulator's info dict and `done` marks finished episodes."""
        self._episode_gates += info["gates_passed"]
        if done.any():
            self._finished_gates.append(self._episode_gates[done].copy())
            self._finished += int(done.sum())
            cause = info["termination_cause"]
            crashed = done & np.isin(cause, CRASH_CAUSES)
            np.add.at(self._crashes_by_gate, info["gate_index"][crashed].astype(np.int64), 1)
            self._episode_gates[done] = 0

    def finish_update(self) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        """The scalar metrics and histograms for the update that just ended, then a fresh tally.

        Metrics (scalars, per update):
          race/gates_per_episode     mean gates passed by the episodes that finished
          race/full_lap_rate         share of those that passed at least as many gates as the track has
                                     (training episodes start at random gates, so this is a proxy for
                                     lap completion; the evaluation measures real laps)
          race/crashes_gate_<k>      share of finished episodes that crashed at gate k
          race/speed_mean, race/speed_max, race/altitude_mean, race/altitude_min
                                     over all drones, at the end of the update
        Histograms: race/speed, race/altitude.
        """
        scalars: dict[str, float] = {}
        if self._finished > 0:
            gates = np.concatenate(self._finished_gates)
            scalars["race/gates_per_episode"] = float(gates.mean())
            scalars["race/full_lap_rate"] = float((gates >= self.num_gates).mean())
            for gate in range(self.num_gates):
                scalars[f"race/crashes_gate_{gate}"] = float(self._crashes_by_gate[gate] / self._finished)
        state = self.env.sim.get_state()
        speed = np.linalg.norm(state[:, 7:10], axis=1)
        altitude = state[:, 2]
        scalars["race/speed_mean"] = float(speed.mean())
        scalars["race/speed_max"] = float(speed.max())
        scalars["race/altitude_mean"] = float(altitude.mean())
        scalars["race/altitude_min"] = float(altitude.min())
        self._reset_tally()
        return scalars, {"race/speed": speed, "race/altitude": altitude}
