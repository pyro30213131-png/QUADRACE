//! The racing task (handoff section 8): fly through the gates of a track in order, as fast as you
//! can, without touching them. It adds its methods to `Env` (the struct is in `env.rs`); the gate
//! geometry and the crossing test are in `track.rs`.
//!
//! What this file holds:
//!
//! - the **observation**, 43 values, everything relative to the drone;
//! - the **reward**, five terms, so each can be logged on its own;
//! - the **episode ends**, with the termination-cause codes of handoff section 8;
//! - the **resets**: training episodes start at a random gate, evaluation episodes at rest
//!   before gate 0.
//!
//! One policy step runs the 10 physics substeps one by one, and after each one tests the segment
//! the drone just flew against every gate (handoff section 8: "Run the crossing test every
//! physics substep"). A drone at 20 m/s moves 0.4 m per policy step, more than the frame is
//! wide, and a straight line from where it was to where it is can differ from the curve it
//! actually flew, so the test uses the short substep segments (2 ms, 4 cm at 20 m/s).

use std::f64::consts::TAU;

use rand::RngExt;

use crate::dynamics::{State, action_to_commands, physics_substep_with_controller};
use crate::env::{
    CAUSE_ALTITUDE, CAUSE_FRAME_HIT, CAUSE_MISSED_GATE, CAUSE_NO_GATE, CAUSE_NONE,
    CAUSE_OUT_OF_BOUNDS, CAUSE_TIME_LIMIT, Env, NUM_REWARD_TERMS, uniform_in_ball,
};
use crate::math::{Quat, Vec3};
use crate::params::DroneParams;
use crate::randomize::{Perturbation, Randomization, add_noise, hover_action};
use crate::track::{GateEvent, Track};

/// Number of values in the racing observation (handoff section 8).
pub const RACE_OBS_DIM: usize = 43;
/// Names of the five racing reward terms, in the order of `info["reward_terms"]`.
pub const RACE_REWARD_TERM_NAMES: [&str; NUM_REWARD_TERMS] = [
    "progress",
    "gate_bonus",
    "rate_penalty",
    "action_penalty",
    "crash",
];

/// Where a racing episode starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartMode {
    /// Training: a random gate, on the way to it from the gate before (handoff section 8, "Resets").
    RandomGate,
    /// Evaluation: at rest, `line_distance` before gate 0 along its pass direction.
    StartLine,
}

/// The racing task's settings, read from a track YAML such as `configs/track_fig8.yaml`.
#[derive(Clone, Debug)]
pub struct RaceConfig {
    pub track: Track,
    pub max_seconds: f64,     // episode time limit (truncation, cause 6)
    pub no_gate_seconds: f64, // no gate passed for this long: truncation, cause 5
    pub min_altitude: f64,    // m: below this the drone has hit the ground (cause 3)
    pub max_altitude: f64,    // m: above this the episode ends (cause 4)
    pub bounds_margin: f64,   // m: further than this outside the gates' x-y box ends it (cause 4)

    pub start: StartMode,
    // Random-gate resets (training).
    pub start_min_fraction: f64, // spawn this far along previous gate -> target gate ...
    pub start_max_fraction: f64, // ... up to this far (fractions of the way)
    pub stacked_gate_distance: f64, // gates closer than this horizontally count as stacked, m
    pub stacked_beyond_min: f64, // stacked: spawn this far beyond the previous gate ...
    pub stacked_beyond_max: f64, // ... up to this far, along its pass direction, m
    pub start_position_noise: f64, // m, uniform in a ball
    pub start_yaw_noise: f64,    // rad, off the direction of travel
    pub start_max_tilt: f64,     // rad
    pub start_max_speed: f64,    // m/s, along the direction of travel
    pub start_min_altitude: f64, // m: spawn at least this high
    // Start-line resets (evaluation).
    pub line_distance: f64,       // m before gate 0 (the handoff says 3)
    pub line_position_noise: f64, // m; 0 is the handoff's exact start
    /// Training only: the share of random-gate resets that instead start at rest before gate 0, the way an
    /// evaluation episode does (0 keeps the handoff's training starts exactly; the random numbers drawn do
    /// not change either). Random starts almost never begin at rest, so without this the policy hardly
    /// practises the start of a lap.
    pub start_line_fraction: f64,

    /// Milestone 7: what is randomized at the start of every episode, and the observation noise
    /// (`Randomization::off()` keeps the nominal simulation exactly).
    pub randomization: Randomization,

    pub weight_progress: f64, // reward per metre closer to the target gate
    pub weight_gate: f64,     // reward per gate passed
    pub weight_body_rate: f64,
    pub weight_action_change: f64,
    pub crash_penalty: f64, // penalty, once, when the episode terminates
}

impl RaceConfig {
    /// Episode length in policy steps (30 s at 50 Hz is 1500).
    pub fn max_steps(&self, params: &DroneParams) -> u32 {
        (self.max_seconds * params.policy_hz).round() as u32
    }

    /// Policy steps without a gate pass after which the episode is cut off (6 s is 300).
    pub fn no_gate_steps(&self, params: &DroneParams) -> u32 {
        (self.no_gate_seconds * params.policy_hz).round() as u32
    }

    /// Check the values make sense, so a bad config fails with a message instead of misbehaving.
    pub fn validate(&self, params: &DroneParams) -> Result<(), String> {
        let non_negative = |name: &str, value: f64| {
            if value.is_finite() && value >= 0.0 {
                Ok(())
            } else {
                Err(format!(
                    "track_cfg: {name} must be a number >= 0, got {value}"
                ))
            }
        };
        non_negative("termination.min_altitude", self.min_altitude)?;
        non_negative("termination.bounds_margin", self.bounds_margin)?;
        non_negative("reset.min_altitude", self.start_min_altitude)?;
        non_negative("reset.position_noise", self.start_position_noise)?;
        non_negative("reset.yaw_noise", self.start_yaw_noise)?;
        non_negative("reset.max_tilt", self.start_max_tilt)?;
        non_negative("reset.max_speed", self.start_max_speed)?;
        non_negative("reset.stacked_gate_distance", self.stacked_gate_distance)?;
        non_negative("reset.stacked_beyond_min", self.stacked_beyond_min)?;
        non_negative("reset.start_line_distance", self.line_distance)?;
        non_negative("reset.start_line_noise", self.line_position_noise)?;
        if !(self.start_line_fraction.is_finite()
            && (0.0..=1.0).contains(&self.start_line_fraction))
        {
            return Err(format!(
                "track_cfg: reset.start_line_fraction must be between 0 and 1, got {}",
                self.start_line_fraction
            ));
        }
        for (name, value) in [
            ("reward.progress", self.weight_progress),
            ("reward.gate", self.weight_gate),
            ("reward.body_rate", self.weight_body_rate),
            ("reward.action_change", self.weight_action_change),
            ("reward.crash", self.crash_penalty),
        ] {
            if !value.is_finite() {
                return Err(format!(
                    "track_cfg: {name} must be a finite number, got {value}"
                ));
            }
        }
        if !(self.max_altitude.is_finite() && self.max_altitude > self.min_altitude) {
            return Err(
                "track_cfg: termination.max_altitude must be above termination.min_altitude"
                    .to_string(),
            );
        }
        if !(self.max_seconds.is_finite() && self.max_steps(params) >= 1) {
            return Err(
                "track_cfg: episode.max_seconds must allow at least one policy step".to_string(),
            );
        }
        if !(self.no_gate_seconds.is_finite() && self.no_gate_steps(params) >= 1) {
            return Err(
                "track_cfg: episode.no_gate_seconds must allow at least one policy step"
                    .to_string(),
            );
        }
        let fractions_ok = self.start_min_fraction.is_finite()
            && self.start_max_fraction.is_finite()
            && 0.0 <= self.start_min_fraction
            && self.start_min_fraction <= self.start_max_fraction
            && self.start_max_fraction <= 1.0;
        if !fractions_ok {
            return Err("track_cfg: reset.min_fraction and reset.max_fraction must satisfy 0 <= min <= max <= 1".to_string());
        }
        if !(self.stacked_beyond_max.is_finite()
            && self.stacked_beyond_max >= self.stacked_beyond_min)
        {
            return Err(
                "track_cfg: reset.stacked_beyond_max must be at least reset.stacked_beyond_min"
                    .to_string(),
            );
        }
        if self.start_max_tilt >= std::f64::consts::FRAC_PI_2 {
            return Err("track_cfg: reset.max_tilt must be less than pi/2 (a drone that starts on its side cannot recover)".to_string());
        }
        if self.track.len() > usize::from(u8::MAX) {
            return Err("track_cfg: a track can have at most 255 gates".to_string());
        }
        self.randomization.validate(params, self.track.len())?;
        Ok(())
    }
}

impl Env {
    // ----- resets -----

    /// Start a new racing episode (handoff section 8, "Resets"), and write its first observation
    /// into `out.obs`.
    pub fn reset_race(&mut self, params: &DroneParams, race: &RaceConfig) {
        // This episode's drone, delay and gate positions (milestone 7). Nothing is drawn for a range of 0,
        // so with randomization off the random numbers below are exactly what they always were.
        self.perturbation =
            Perturbation::sample(&mut self.rng, &race.randomization, params, race.track.len());
        let actual = self.perturbation.apply(params); // the drone the episode starts with (its hover thrust)
        let params = &actual;
        match race.start {
            StartMode::RandomGate => {
                // A random number is drawn only when the mixture is switched on, so with the default (0) the
                // stream of random starts is exactly what it always was.
                let from_line = race.start_line_fraction > 0.0
                    && self.rng.random::<f64>() < race.start_line_fraction;
                if from_line {
                    self.reset_race_start_line(params, race);
                } else {
                    self.reset_race_random_gate(params, race);
                }
            }
            StartMode::StartLine => self.reset_race_start_line(params, race),
        }
    }

    /// Training start: pick a random target gate and spawn on the way to it.
    ///
    /// The spawn point is a random fraction of the way along the straight line from the previous
    /// gate's centre to the target's centre, or, if the two gates are stacked (less than
    /// `stacked_gate_distance` apart horizontally), `stacked_beyond_min..max` metres beyond the
    /// previous gate along its pass direction. The drone then gets position noise, a yaw close to
    /// its direction of travel, a small tilt, and a speed along the direction of travel.
    fn reset_race_random_gate(&mut self, params: &DroneParams, race: &RaceConfig) {
        let track = &race.track;
        let count = track.len();
        let target = self.rng.random_range(0..count);
        let previous = (target + count - 1) % count;
        let previous_gate = &track.gates[previous];
        let target_center_w = track.gates[target].center_w;
        let previous_center_w = previous_gate.center_w;

        let gap_x = target_center_w.x - previous_center_w.x;
        let gap_y = target_center_w.y - previous_center_w.y;
        let horizontal_gap = (gap_x * gap_x + gap_y * gap_y).sqrt();
        let base_w = if horizontal_gap < race.stacked_gate_distance {
            let beyond = self
                .rng
                .random_range(race.stacked_beyond_min..=race.stacked_beyond_max);
            previous_center_w + previous_gate.normal_w() * beyond
        } else {
            let fraction = self
                .rng
                .random_range(race.start_min_fraction..=race.start_max_fraction);
            previous_center_w + (target_center_w - previous_center_w) * fraction
        };

        // Direction of travel: from the spawn point (before the noise) to the target gate.
        let to_target_w = target_center_w - base_w;
        let distance = to_target_w.norm();
        let direction_w = if distance > 1e-9 {
            to_target_w / distance
        } else {
            track.gates[target].normal_w()
        };

        let mut pos_w = base_w + uniform_in_ball(&mut self.rng, race.start_position_noise);
        pos_w.z = pos_w.z.max(race.start_min_altitude);

        let heading = direction_w.y.atan2(direction_w.x);
        let yaw = heading
            + self
                .rng
                .random_range(-race.start_yaw_noise..=race.start_yaw_noise);
        let tilt = self.rng.random_range(0.0..=race.start_max_tilt);
        let tilt_azimuth = self.rng.random_range(0.0..TAU);
        let quat = yawed_and_tilted(yaw, tilt, tilt_azimuth);

        let speed = self.rng.random_range(0.0..=race.start_max_speed);
        let state = State {
            pos_w,
            quat,
            vel_w: direction_w * speed,
            omega_b: Vec3::ZERO,
            thrust: [params.mass * params.gravity / 4.0; 4], // motors start at hover thrust
        };
        self.begin_race_episode(state, target, race);
    }

    /// Evaluation start: at rest, `line_distance` before gate 0 along its pass direction, level,
    /// facing the gate. With `line_position_noise` above 0 the position is shifted a little.
    fn reset_race_start_line(&mut self, params: &DroneParams, race: &RaceConfig) {
        let gate = &race.track.gates[0];
        let normal_w = gate.normal_w();
        let mut pos_w = gate.center_w - normal_w * race.line_distance;
        pos_w = pos_w + uniform_in_ball(&mut self.rng, race.line_position_noise);
        pos_w.z = pos_w.z.max(race.start_min_altitude);
        let state = State {
            pos_w,
            quat: yawed_and_tilted(normal_w.y.atan2(normal_w.x), 0.0, 0.0),
            vel_w: Vec3::ZERO,
            omega_b: Vec3::ZERO,
            thrust: [params.mass * params.gravity / 4.0; 4],
        };
        self.begin_race_episode(state, 0, race);
    }

    /// Put the drone in `state` heading for gate `target`, zero the episode counters, and write
    /// the first observation.
    fn begin_race_episode(&mut self, state: State, target: usize, race: &RaceConfig) {
        self.state = state;
        self.target_gate = target;
        self.steps = 0;
        self.steps_since_gate = 0;
        self.prev_action = [0.0; 4];
        let obs = self.observe(race);
        self.out.obs[..RACE_OBS_DIM].copy_from_slice(&obs);
    }

    /// What the policy sees now: the exact observation, with the episode's observation noise added.
    /// The noise is new every call. With `gates_visible` off the corners are those of the configured
    /// gates, even if this episode's gates were moved (a map error); with it on they are the real ones.
    fn observe(&mut self, race: &RaceConfig) -> [f32; RACE_OBS_DIM] {
        let seen_shifts: &[Vec3] = if race.randomization.gates_visible {
            &self.perturbation.gate_shift_w
        } else {
            &[]
        };
        let mut obs = race_observation(
            &self.state,
            &race.track,
            self.target_gate,
            &self.prev_action,
            seen_shifts,
        );
        let ranges = &race.randomization;
        add_noise(&mut obs[0..3], ranges.noise_velocity, &mut self.rng); // velocity, body frame
        add_noise(&mut obs[12..15], ranges.noise_rates, &mut self.rng); // body rates
        add_noise(&mut obs[15..39], ranges.noise_corners, &mut self.rng); // the 8 gate corners
        obs
    }

    /// Replace the state (used by `set_state`) and restart the episode counters, heading for gate
    /// `target_gate`. The next `step` reports the observation; this one does not rewrite `out`.
    pub fn set_race_state(&mut self, state: State, target_gate: usize) {
        self.state = state;
        self.target_gate = target_gate;
        self.steps = 0;
        self.steps_since_gate = 0;
        self.prev_action = [0.0; 4];
    }

    // ----- stepping -----

    /// Advance one 50 Hz policy step of the racing task and record everything in `out`.
    ///
    /// Order: ten physics substeps, each followed by the gate-crossing test of the segment it
    /// flew; then the reward, the episode-end checks and the observation. A frame hit or a missed
    /// gate stops the physics at that substep. If the episode ended, the environment resets
    /// itself: `out.obs` becomes the first observation of the next episode and `out.final_obs`
    /// keeps the last one of the episode that just ended.
    pub fn step_race(&mut self, params: &DroneParams, race: &RaceConfig, action: [f64; 4]) {
        let track = &race.track;
        let gate_count = track.len();
        // `params` is the drone as configured, which is what the action mapping and the rate
        // controller believe; `actual` is the drone of this episode (the same unless randomized).
        let nominal = params;
        let actual = self.perturbation.apply(nominal);
        // The action the drone actually flies on: out-of-range values are clipped.
        let action = action.map(|v| v.clamp(-1.0, 1.0));
        let dt = nominal.dt();
        let substeps = nominal.substeps_per_action();
        let start_pos_w = self.state.pos_w;

        // Command delay: substep k flies on the command given `delay` substeps earlier, which is this
        // step's action, the previous step's, or the one before that. Before the first action of an
        // episode the drone is taken to have been commanded hover.
        if self.steps == 0 {
            self.delay_history = [hover_action(nominal, &actual); 2];
        }
        let delay = self.perturbation.delay_substeps;
        let commands = [
            action_to_commands(nominal, action),
            action_to_commands(nominal, self.delay_history[0]),
            action_to_commands(nominal, self.delay_history[1]),
        ];
        self.delay_history = [action, self.delay_history[0]];

        let mut gates_passed: u8 = 0;
        // How the episode ended during the substeps, if it did: (cause code, gate index).
        let mut gate_ending: Option<(u8, usize)> = None;

        for k in 0..substeps {
            let which = if delay <= k {
                0
            } else if delay - k <= substeps {
                1
            } else {
                2
            };
            let (thrust_cmd, omega_cmd_b) = commands[which];
            let before_w = self.state.pos_w;
            self.state = physics_substep_with_controller(
                &actual,
                nominal,
                &self.state,
                thrust_cmd,
                omega_cmd_b,
                dt,
            );
            let after_w = self.state.pos_w;

            // Every gate is tested against the target as it was at the start of this substep. A gate that
            // is really `shift` away from its configured place is tested by moving the segment the other way.
            let target = self.target_gate;
            for gate in 0..gate_count {
                let shift_w = self.perturbation.gate_shift(gate);
                match track.event(gate, gate == target, before_w - shift_w, after_w - shift_w) {
                    GateEvent::None => {}
                    GateEvent::Pass => {
                        gates_passed += 1;
                        self.target_gate = (target + 1) % gate_count;
                    }
                    GateEvent::FrameHit => {
                        gate_ending.get_or_insert((CAUSE_FRAME_HIT, gate));
                    }
                    GateEvent::Missed => {
                        gate_ending.get_or_insert((CAUSE_MISSED_GATE, gate));
                    }
                }
            }
            if gate_ending.is_some() {
                break;
            }
        }
        debug_assert!(
            self.state.validate().is_ok(),
            "state went bad: {:?}",
            self.state.validate()
        );

        self.steps += 1;
        if gates_passed > 0 {
            self.steps_since_gate = 0;
        } else {
            self.steps_since_gate += 1;
        }
        let pos_w = self.state.pos_w;

        // Episode ends. Termination (codes 1 to 4): the task is over. Truncation (5 and 6): cut off.
        // A gate event came first in time, so it wins over the checks at the end of the step.
        let ending = gate_ending.or_else(|| {
            if pos_w.z < race.min_altitude {
                Some((CAUSE_ALTITUDE, self.target_gate))
            } else if pos_w.z > race.max_altitude
                || track.outside_bounds_xy(pos_w, race.bounds_margin)
            {
                Some((CAUSE_OUT_OF_BOUNDS, self.target_gate))
            } else {
                None
            }
        });
        let terminated = ending.is_some();
        let out_of_time = self.steps >= race.max_steps(params);
        let no_gate = self.steps_since_gate >= race.no_gate_steps(params);
        let truncated = !terminated && (out_of_time || no_gate);
        let cause = match ending {
            Some((cause, _)) => cause,
            None if truncated && out_of_time => CAUSE_TIME_LIMIT,
            None if truncated => CAUSE_NO_GATE,
            None => CAUSE_NONE,
        };
        let gate_index = ending.map_or(self.target_gate, |(_, gate)| gate);

        // Reward terms, already weighted, so that they add up to the step's reward.
        // Progress is measured toward the target gate as it is NOW: if a gate was passed in this
        // step, both the distance at the start and the one at the end are taken to the new target,
        // so passing a gate never makes the progress term jump negative (handoff section 8).
        let target_center_w =
            track.gates[self.target_gate].center_w + self.perturbation.gate_shift(self.target_gate);
        let gained = (start_pos_w - target_center_w).norm() - (pos_w - target_center_w).norm();
        let omega_b = self.state.omega_b;
        let mut action_change_sq = 0.0;
        for i in 0..4 {
            let change = action[i] - self.prev_action[i];
            action_change_sq += change * change;
        }
        let terms = [
            race.weight_progress * gained,
            race.weight_gate * f64::from(gates_passed),
            -race.weight_body_rate * omega_b.dot(omega_b),
            -race.weight_action_change * action_change_sq,
            if terminated { -race.crash_penalty } else { 0.0 },
        ];
        let reward: f64 = terms.iter().sum();

        self.prev_action = action;
        let obs = self.observe(race);
        self.out.reward = reward as f32;
        self.out.reward_terms = terms.map(|t| t as f32);
        self.out.terminated = terminated;
        self.out.truncated = truncated;
        self.out.cause = cause;
        self.out.gates_passed = gates_passed;
        self.out.gate_index = gate_index as u8; // validate() limits a track to 255 gates
        self.out.obs[..RACE_OBS_DIM].copy_from_slice(&obs);
        self.out.final_obs[..RACE_OBS_DIM].copy_from_slice(&obs);

        if terminated || truncated {
            self.reset_race(params, race); // overwrites out.obs with the next episode's first observation
        }
    }
}

/// The attitude of a drone yawed by `yaw` about the world z axis and then tilted by `tilt`
/// about a horizontal axis that points `azimuth` away from the (yawed) x axis. The thrust axis
/// ends up exactly `tilt` away from vertical.
fn yawed_and_tilted(yaw: f64, tilt: f64, azimuth: f64) -> Quat {
    let (sin_yaw, cos_yaw) = (0.5 * yaw).sin_cos();
    let (sin_tilt, cos_tilt) = (0.5 * tilt).sin_cos();
    let yaw_quat = Quat::new(cos_yaw, 0.0, 0.0, sin_yaw);
    let tilt_quat = Quat::new(
        cos_tilt,
        sin_tilt * azimuth.cos(),
        sin_tilt * azimuth.sin(),
        0.0,
    );
    yaw_quat.multiply(tilt_quat).normalized()
}

/// The racing observation, 43 values, everything relative to the drone (handoff section 8):
///
/// | part | size |
/// | --- | --- |
/// | velocity in the body frame | 3 |
/// | rotation matrix, body to world, row-major | 9 |
/// | body rates | 3 |
/// | four opening corners of the next gate, in the body frame | 12 |
/// | four opening corners of the gate after it, in the body frame | 12 |
/// | previous action | 4 |
///
/// "The next gate" is `target_gate`; "the gate after it" is the one following, wrapping round
/// to gate 0 after the last. Corners are in the order top-left, top-right, bottom-right,
/// bottom-left as seen while approaching, and at the current opening scale.
///
/// `gate_shifts_w[g]` is how far the observation shows gate `g` from its configured place; an
/// empty slice (or a gate beyond the slice) shows it where the track file puts it.
pub fn race_observation(
    state: &State,
    track: &Track,
    target_gate: usize,
    prev_action: &[f64; 4],
    gate_shifts_w: &[Vec3],
) -> [f32; RACE_OBS_DIM] {
    let rot = state.quat.to_rotation_matrix(); // body to world
    let vel_b = rot.transpose_mul_vec(state.vel_w); // R^T v_w

    let mut obs = [0.0_f32; RACE_OBS_DIM];
    obs[0] = vel_b.x as f32;
    obs[1] = vel_b.y as f32;
    obs[2] = vel_b.z as f32;
    for row in 0..3 {
        for col in 0..3 {
            obs[3 + 3 * row + col] = rot.rows[row][col] as f32;
        }
    }
    obs[12] = state.omega_b.x as f32;
    obs[13] = state.omega_b.y as f32;
    obs[14] = state.omega_b.z as f32;

    let next_gate = (target_gate + 1) % track.len();
    for (slot, gate) in [target_gate, next_gate].into_iter().enumerate() {
        let shift_w = gate_shifts_w.get(gate).copied().unwrap_or(Vec3::ZERO);
        for (corner_index, corner_w) in track.corners_w(gate).into_iter().enumerate() {
            let corner_b = rot.transpose_mul_vec(corner_w + shift_w - state.pos_w); // R^T (corner - position)
            let start = 15 + 12 * slot + 3 * corner_index;
            obs[start] = corner_b.x as f32;
            obs[start + 1] = corner_b.y as f32;
            obs[start + 2] = corner_b.z as f32;
        }
    }
    for i in 0..4 {
        obs[39 + i] = prev_action[i] as f32;
    }
    obs
}

/// A race config for Rust unit tests: the four-gate square from `track::test_support` at the
/// nominal opening, with the handoff's starting values for everything else. Nothing checks these
/// equal `configs/track_fig8.yaml`; real runs always read the YAML.
#[cfg(test)]
pub fn test_race_config() -> RaceConfig {
    RaceConfig {
        track: crate::track::test_support::square_track(1.0),
        max_seconds: 30.0,
        no_gate_seconds: 6.0,
        min_altitude: 0.1,
        max_altitude: 8.0,
        bounds_margin: 5.0,
        start: StartMode::RandomGate,
        start_min_fraction: 0.1,
        start_max_fraction: 0.6,
        stacked_gate_distance: 2.0,
        stacked_beyond_min: 0.5,
        stacked_beyond_max: 2.0,
        start_position_noise: 0.5,
        start_yaw_noise: 0.3,
        start_max_tilt: 0.2,
        start_max_speed: 8.0,
        start_min_altitude: 0.5,
        line_distance: 3.0,
        line_position_noise: 0.0,
        start_line_fraction: 0.0,
        randomization: Randomization::off(),
        weight_progress: 1.0,
        weight_gate: 2.5,
        weight_body_rate: 0.0002,
        weight_action_change: 0.002,
        crash_penalty: 5.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamics::{physics_substep, policy_step};
    use crate::params::test_params;
    use crate::track::{Gate, test_support::gate_facing_x};

    /// The action that holds a level drone at constant altitude (all other channels zero).
    fn hover_action(params: &DroneParams) -> [f64; 4] {
        [
            2.0 * params.mass * params.gravity / (4.0 * params.thrust_max) - 1.0,
            0.0,
            0.0,
            0.0,
        ]
    }

    /// A drone level at `pos_w` with velocity `vel_w`, motors at hover thrust, heading for `target`.
    /// Under the hover action it flies a straight line at constant velocity (no drag).
    fn flying(
        params: &DroneParams,
        _race: &RaceConfig,
        pos_w: Vec3,
        vel_w: Vec3,
        target: usize,
    ) -> Env {
        let mut state = State::level_at(pos_w, params.mass * params.gravity / 4.0);
        state.vel_w = vel_w;
        let mut env = Env::new(state, 1);
        env.set_race_state(state, target);
        env
    }

    /// A spot that lies in none of the four gate planes, inside the track area, at gate height.
    fn quiet_spot() -> Vec3 {
        Vec3::new(4.0, 4.0, 2.0)
    }

    fn close(a: f32, b: f64) -> bool {
        (f64::from(a) - b).abs() < 1e-5
    }

    // ----- observation -----

    #[test]
    fn the_observation_has_43_values_in_the_documented_order() {
        // A level drone at rest at (3, 0, 2): gate 0 is 2 m ahead, gate 1 at (10, 5, 2) is 7 m
        // ahead and 5 m to the left.
        let race = test_race_config();
        let state = State::level_at(Vec3::new(3.0, 0.0, 2.0), 1.0);
        let obs = race_observation(&state, &race.track, 0, &[0.1, -0.2, 0.3, -0.4], &[]);
        assert_eq!(obs.len(), 43);
        assert_eq!(&obs[0..3], &[0.0, 0.0, 0.0]); // velocity
        assert_eq!(&obs[3..12], &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]); // rotation matrix
        assert_eq!(&obs[12..15], &[0.0, 0.0, 0.0]); // body rates
        // Next gate (gate 0, facing +x, h = 0.5): top-left corner is 2 m ahead, 0.5 left, 0.5 up.
        assert_eq!(&obs[15..18], &[2.0, 0.5, 0.5]);
        assert_eq!(&obs[18..21], &[2.0, -0.5, 0.5]); // top-right
        assert_eq!(&obs[21..24], &[2.0, -0.5, -0.5]); // bottom-right
        assert_eq!(&obs[24..27], &[2.0, 0.5, -0.5]); // bottom-left
        // The gate after it (gate 1, at (10, 5, 2) facing +y). Its top-left corner as seen
        // approaching along +y has left = world -x, so it is at (10 - 0.5, 5, 2 + 0.5).
        assert!(close(obs[27], 6.5) && close(obs[28], 5.0) && close(obs[29], 0.5));
        assert_eq!(&obs[39..43], &[0.1_f32, -0.2, 0.3, -0.4]); // previous action
    }

    #[test]
    fn the_observation_is_in_the_body_frame() {
        // Yawed 90 degrees (body x along world y). Gate 0's centre is 2 m along world +x, which is
        // 2 m to the drone's right (body -y). Velocity 3 m/s along world +x is body -y too.
        let race = test_race_config();
        let half = 0.5_f64.sqrt();
        let mut state = State::level_at(Vec3::new(3.0, 0.0, 2.0), 1.0);
        state.quat = Quat::new(half, 0.0, 0.0, half);
        state.vel_w = Vec3::new(3.0, 0.0, 0.0);
        let obs = race_observation(&state, &race.track, 0, &[0.0; 4], &[]);
        assert!(
            close(obs[0], 0.0) && close(obs[1], -3.0) && close(obs[2], 0.0),
            "{:?}",
            &obs[0..3]
        );
        // Gate 0's top-left corner is at world (5, 0.5, 2.5) - (3, 0, 2) = (2, 0.5, 0.5); in the body
        // frame that is (0.5, -2.0, 0.5).
        assert!(
            close(obs[15], 0.5) && close(obs[16], -2.0) && close(obs[17], 0.5),
            "{:?}",
            &obs[15..18]
        );
    }

    #[test]
    fn the_gate_after_the_last_is_gate_zero() {
        let race = test_race_config(); // 4 gates
        let state = State::level_at(Vec3::new(0.0, 0.0, 2.0), 1.0);
        let obs = race_observation(&state, &race.track, 3, &[0.0; 4], &[]);
        // "Next" is gate 3, at (0, 5, 2) facing -y; "after it" is gate 0, at (5, 0, 2) facing +x.
        // Gate 0's first corner (top-left) is at (5, 0.5, 2.5): 5 ahead, 0.5 left, 0.5 up.
        assert_eq!(&obs[27..30], &[5.0, 0.5, 0.5]);
    }

    #[test]
    fn the_observation_follows_the_opening_scale() {
        let mut race = test_race_config();
        race.track = crate::track::test_support::square_track(2.0);
        let state = State::level_at(Vec3::new(3.0, 0.0, 2.0), 1.0);
        let obs = race_observation(&state, &race.track, 0, &[0.0; 4], &[]);
        assert_eq!(&obs[15..18], &[2.0, 1.0, 1.0]); // h = 1.0 now
    }

    // ----- gates in a step -----

    #[test]
    fn flying_through_the_target_gate_scores_a_gate_and_advances_the_target() {
        let (params, race) = (test_params(), test_race_config());
        // 0.05 m before gate 0 (at x = 5), flying +x at 10 m/s: it crosses the plane within the step.
        let mut env = flying(
            &params,
            &race,
            Vec3::new(4.95, 0.0, 2.0),
            Vec3::new(10.0, 0.0, 0.0),
            0,
        );
        env.step_race(&params, &race, hover_action(&params));
        assert_eq!(env.out.gates_passed, 1);
        assert_eq!(env.target_gate, 1);
        assert!(!env.out.terminated && !env.out.truncated);
        assert_eq!(f64::from(env.out.reward_terms[1]), race.weight_gate);
        assert_eq!(env.out.cause, CAUSE_NONE);
        assert_eq!(env.steps_since_gate, 0);
    }

    #[test]
    fn a_frame_hit_ends_the_episode_with_the_crash_penalty() {
        let (params, race) = (test_params(), test_race_config());
        // Through gate 0's plane 0.5 m to the left of the centre: m = 0.5 is in the frame band (0.35, 0.8].
        let mut env = flying(
            &params,
            &race,
            Vec3::new(4.95, 0.5, 2.0),
            Vec3::new(10.0, 0.0, 0.0),
            0,
        );
        env.step_race(&params, &race, hover_action(&params));
        assert!(env.out.terminated && !env.out.truncated);
        assert_eq!(env.out.cause, CAUSE_FRAME_HIT);
        assert_eq!(env.out.gate_index, 0);
        assert_eq!(env.out.gates_passed, 0);
        assert_eq!(f64::from(env.out.reward_terms[4]), -race.crash_penalty);
        assert_eq!(f64::from(env.out.reward_terms[1]), 0.0);
    }

    #[test]
    fn a_frame_hit_on_a_gate_that_is_not_the_target_also_ends_the_episode() {
        let (params, race) = (test_params(), test_race_config());
        // Target is gate 2, but the drone clips the frame of gate 0.
        let mut env = flying(
            &params,
            &race,
            Vec3::new(4.95, 0.5, 2.0),
            Vec3::new(10.0, 0.0, 0.0),
            2,
        );
        env.step_race(&params, &race, hover_action(&params));
        assert!(env.out.terminated);
        assert_eq!(env.out.cause, CAUSE_FRAME_HIT);
        assert_eq!(
            env.out.gate_index, 0,
            "the gate that was hit, not the target"
        );
    }

    #[test]
    fn missing_the_target_gate_by_a_wide_margin_ends_the_episode() {
        let (params, race) = (test_params(), test_race_config());
        // 1.5 m to the left: m = 1.5 is past the frame (0.8) but inside 2.6.
        let mut env = flying(
            &params,
            &race,
            Vec3::new(4.95, 1.5, 2.0),
            Vec3::new(10.0, 0.0, 0.0),
            0,
        );
        env.step_race(&params, &race, hover_action(&params));
        assert!(env.out.terminated);
        assert_eq!(env.out.cause, CAUSE_MISSED_GATE);
        assert_eq!(env.out.gate_index, 0);
        assert_eq!(f64::from(env.out.reward_terms[4]), -race.crash_penalty);
    }

    #[test]
    fn flying_far_past_a_gate_is_ignored() {
        let (params, race) = (test_params(), test_race_config());
        // 3 m to the side: beyond 2 * (2h + 2w) = 2.6, so not even a missed gate.
        let mut env = flying(
            &params,
            &race,
            Vec3::new(4.95, 3.0, 2.0),
            Vec3::new(10.0, 0.0, 0.0),
            0,
        );
        env.step_race(&params, &race, hover_action(&params));
        assert!(!env.out.terminated && !env.out.truncated);
        assert_eq!(env.target_gate, 0);
    }

    #[test]
    fn passing_a_gate_that_is_not_the_target_changes_nothing() {
        let (params, race) = (test_params(), test_race_config());
        let mut env = flying(
            &params,
            &race,
            Vec3::new(4.95, 0.0, 2.0),
            Vec3::new(10.0, 0.0, 0.0),
            2,
        );
        env.step_race(&params, &race, hover_action(&params));
        assert_eq!(env.out.gates_passed, 0);
        assert_eq!(env.target_gate, 2);
        assert!(!env.out.terminated);
        assert_eq!(f64::from(env.out.reward_terms[1]), 0.0);
    }

    #[test]
    fn crossing_the_target_gate_backwards_is_ignored() {
        let (params, race) = (test_params(), test_race_config());
        let mut env = flying(
            &params,
            &race,
            Vec3::new(5.05, 0.0, 2.0),
            Vec3::new(-10.0, 0.0, 0.0),
            0,
        );
        env.step_race(&params, &race, hover_action(&params));
        assert_eq!(env.out.gates_passed, 0);
        assert_eq!(env.target_gate, 0);
        assert!(!env.out.terminated);
    }

    #[test]
    fn the_gate_is_found_even_if_the_drone_ends_the_step_far_beyond_it() {
        // At 20 m/s the drone moves 0.4 m per policy step, more than the frame is wide. It starts
        // 0.1 m before the gate and ends the step 0.3 m after it; the crossing is found anyway.
        let (params, race) = (test_params(), test_race_config());
        let mut env = flying(
            &params,
            &race,
            Vec3::new(4.9, 0.0, 2.0),
            Vec3::new(20.0, 0.0, 0.0),
            0,
        );
        env.step_race(&params, &race, hover_action(&params));
        assert_eq!(env.out.gates_passed, 1);
        assert!(
            env.state.pos_w.x > 5.25,
            "the drone ended the step well beyond the gate"
        );
    }

    #[test]
    fn the_target_wraps_round_to_gate_zero_after_the_last_gate() {
        let (params, race) = (test_params(), test_race_config());
        // Gate 3 is at (0, 5, 2) facing -y: fly along -y through its centre.
        let mut env = flying(
            &params,
            &race,
            Vec3::new(0.0, 5.05, 2.0),
            Vec3::new(0.0, -10.0, 0.0),
            3,
        );
        env.step_race(&params, &race, hover_action(&params));
        assert_eq!(env.out.gates_passed, 1);
        assert_eq!(env.target_gate, 0);
    }

    #[test]
    fn passing_a_gate_resets_the_no_gate_clock() {
        let (params, race) = (test_params(), test_race_config());
        let mut env = flying(&params, &race, quiet_spot(), Vec3::ZERO, 0);
        for _ in 0..10 {
            env.step_race(&params, &race, hover_action(&params));
        }
        assert_eq!(env.steps_since_gate, 10);
        let mut env = flying(
            &params,
            &race,
            Vec3::new(4.95, 0.0, 2.0),
            Vec3::new(10.0, 0.0, 0.0),
            0,
        );
        env.steps_since_gate = 200;
        env.step_race(&params, &race, hover_action(&params));
        assert_eq!(env.steps_since_gate, 0);
    }

    #[test]
    fn a_step_without_gate_events_is_the_same_physics_as_policy_step() {
        let (params, race) = (test_params(), test_race_config());
        let action = [0.1, 0.2, -0.1, 0.05];
        let mut env = flying(&params, &race, quiet_spot(), Vec3::new(0.3, -0.2, 0.1), 0);
        let expected = policy_step(&params, &env.state, action);
        env.step_race(&params, &race, action);
        assert_eq!(env.state, expected);
    }

    // ----- reward -----

    #[test]
    fn progress_is_the_distance_gained_toward_the_target_gate() {
        let (params, race) = (test_params(), test_race_config());
        // From (2, 0, 2) at 5 m/s toward gate 0's centre (5, 0, 2): 0.1 m closer per step.
        let mut env = flying(
            &params,
            &race,
            Vec3::new(2.0, 0.0, 2.0),
            Vec3::new(5.0, 0.0, 0.0),
            0,
        );
        let start = env.state.pos_w;
        env.step_race(&params, &race, hover_action(&params));
        let centre = race.track.gates[0].center_w;
        let expected =
            race.weight_progress * ((start - centre).norm() - (env.state.pos_w - centre).norm());
        assert!((f64::from(env.out.reward_terms[0]) - expected).abs() < 1e-6);
        assert!(
            close(env.out.reward_terms[0], 0.1),
            "{}",
            env.out.reward_terms[0]
        );
    }

    #[test]
    fn moving_away_from_the_target_gate_costs_progress() {
        let (params, race) = (test_params(), test_race_config());
        let mut env = flying(
            &params,
            &race,
            Vec3::new(2.0, 0.0, 2.0),
            Vec3::new(-5.0, 0.0, 0.0),
            0,
        );
        env.step_race(&params, &race, hover_action(&params));
        assert!(
            close(env.out.reward_terms[0], -0.1),
            "{}",
            env.out.reward_terms[0]
        );
    }

    #[test]
    fn passing_a_gate_never_makes_progress_jump_negative() {
        // Start 0.05 m before gate 0 and end 0.15 m after it. Measured to gate 0 the "progress"
        // would be -0.1; the handoff switches to the new target (gate 1, at (10, 5, 2)) on the
        // step the gate is passed, so it is measured to gate 1 and is positive.
        let (params, race) = (test_params(), test_race_config());
        let mut env = flying(
            &params,
            &race,
            Vec3::new(4.95, 0.0, 2.0),
            Vec3::new(10.0, 0.0, 0.0),
            0,
        );
        let start = env.state.pos_w;
        env.step_race(&params, &race, hover_action(&params));
        assert_eq!(env.target_gate, 1);
        let new_center = race.track.gates[1].center_w;
        let expected = (start - new_center).norm() - (env.state.pos_w - new_center).norm();
        assert!(expected > 0.0);
        assert!((f64::from(env.out.reward_terms[0]) - expected).abs() < 1e-6);
    }

    #[test]
    fn the_reward_terms_add_up_to_the_reward() {
        let (params, race) = (test_params(), test_race_config());
        let mut env = flying(
            &params,
            &race,
            Vec3::new(4.95, 0.5, 2.0),
            Vec3::new(10.0, 0.0, 0.0),
            0,
        );
        env.step_race(&params, &race, [0.3, -0.2, 0.1, 0.4]); // ends in a frame hit
        let sum: f32 = env.out.reward_terms.iter().sum();
        assert!((sum - env.out.reward).abs() < 1e-6);
    }

    #[test]
    fn rate_and_action_penalties_follow_their_formulas() {
        let (params, race) = (test_params(), test_race_config());
        let mut env = flying(&params, &race, quiet_spot(), Vec3::ZERO, 0);
        env.prev_action = [0.0, 0.1, 0.0, 0.0];
        let action = [0.0, 0.3, 0.2, 0.0];
        env.step_race(&params, &race, action);
        let change_sq = 0.2_f64.powi(2) + 0.2_f64.powi(2); // (0.3 - 0.1)^2 and (0.2 - 0)^2
        assert!(
            (f64::from(env.out.reward_terms[3]) + race.weight_action_change * change_sq).abs()
                < 1e-9
        );
        let rate_sq = env.state.omega_b.dot(env.state.omega_b);
        assert!(rate_sq > 0.0);
        assert!(
            (f64::from(env.out.reward_terms[2]) + race.weight_body_rate * rate_sq).abs() < 1e-7
        );
    }

    // ----- episode ends -----

    #[test]
    fn hitting_the_ground_ends_the_episode() {
        let (params, race) = (test_params(), test_race_config());
        // At 0.2 m, falling at 10 m/s: 0.2 m lower after the step.
        let mut env = flying(
            &params,
            &race,
            Vec3::new(4.0, 4.0, 0.2),
            Vec3::new(0.0, 0.0, -10.0),
            0,
        );
        env.step_race(&params, &race, hover_action(&params));
        assert!(env.out.terminated && !env.out.truncated);
        assert_eq!(env.out.cause, CAUSE_ALTITUDE);
        assert_eq!(f64::from(env.out.reward_terms[4]), -race.crash_penalty);
    }

    #[test]
    fn leaving_the_track_area_or_going_too_high_ends_the_episode() {
        let (params, race) = (test_params(), test_race_config());
        // Gates span x and y in [0, 10], margin 5: x = 15.5 is outside.
        let mut env = flying(&params, &race, Vec3::new(15.5, 4.0, 2.0), Vec3::ZERO, 0);
        env.step_race(&params, &race, hover_action(&params));
        assert!(env.out.terminated);
        assert_eq!(env.out.cause, CAUSE_OUT_OF_BOUNDS);
        // Above 8 m.
        let mut env = flying(&params, &race, Vec3::new(4.0, 4.0, 8.5), Vec3::ZERO, 0);
        env.step_race(&params, &race, hover_action(&params));
        assert!(env.out.terminated);
        assert_eq!(env.out.cause, CAUSE_OUT_OF_BOUNDS);
    }

    #[test]
    fn five_metres_outside_the_box_is_still_inside() {
        let (params, race) = (test_params(), test_race_config());
        let mut env = flying(&params, &race, Vec3::new(14.9, 4.0, 2.0), Vec3::ZERO, 0);
        env.step_race(&params, &race, hover_action(&params));
        assert!(!env.out.terminated);
    }

    #[test]
    fn six_seconds_without_a_gate_cuts_the_episode_off() {
        let (params, race) = (test_params(), test_race_config());
        let mut env = flying(&params, &race, quiet_spot(), Vec3::ZERO, 0);
        for step in 1..=300 {
            env.step_race(&params, &race, hover_action(&params));
            assert!(!env.out.terminated, "step {step}");
            assert_eq!(env.out.truncated, step == 300, "step {step}");
        }
        assert_eq!(env.out.cause, CAUSE_NO_GATE);
        assert_eq!(
            f64::from(env.out.reward_terms[4]),
            0.0,
            "a truncation is not a crash"
        );
    }

    #[test]
    fn the_time_limit_cuts_the_episode_off() {
        let (params, mut race) = (test_params(), test_race_config());
        race.max_seconds = 2.0; // 100 steps
        race.no_gate_seconds = 10.0;
        let mut env = flying(&params, &race, quiet_spot(), Vec3::ZERO, 0);
        for step in 1..=100 {
            env.step_race(&params, &race, hover_action(&params));
            assert_eq!(env.out.truncated, step == 100, "step {step}");
        }
        assert_eq!(env.out.cause, CAUSE_TIME_LIMIT);
        assert!(!env.out.terminated);
    }

    #[test]
    fn when_both_cut_offs_coincide_the_time_limit_is_reported() {
        let (params, mut race) = (test_params(), test_race_config());
        race.max_seconds = 6.0;
        race.no_gate_seconds = 6.0;
        let mut env = flying(&params, &race, quiet_spot(), Vec3::ZERO, 0);
        for _ in 0..300 {
            env.step_race(&params, &race, hover_action(&params));
        }
        assert!(env.out.truncated);
        assert_eq!(env.out.cause, CAUSE_TIME_LIMIT);
    }

    #[test]
    fn a_step_that_terminates_at_the_time_limit_is_terminated_not_truncated() {
        let (params, mut race) = (test_params(), test_race_config());
        race.max_seconds = 0.02; // one step
        let mut env = flying(
            &params,
            &race,
            Vec3::new(4.95, 0.5, 2.0),
            Vec3::new(10.0, 0.0, 0.0),
            0,
        );
        env.step_race(&params, &race, hover_action(&params));
        assert!(env.out.terminated);
        assert!(!env.out.truncated);
        assert_eq!(env.out.cause, CAUSE_FRAME_HIT);
    }

    #[test]
    fn a_frame_hit_stops_the_physics_at_that_substep() {
        // The drone reaches gate 0's plane in the first substep (x from 4.99 to 5.01) and hits the
        // frame there. final_obs is the observation at that moment: gate 0's corners are 0.01 m
        // behind the drone, not the 0.19 m they would be if all ten substeps had been flown.
        let (params, race) = (test_params(), test_race_config());
        let mut env = flying(
            &params,
            &race,
            Vec3::new(4.99, 0.5, 2.0),
            Vec3::new(10.0, 0.0, 0.0),
            0,
        );
        env.step_race(&params, &race, hover_action(&params));
        assert_eq!(env.out.cause, CAUSE_FRAME_HIT);
        assert!(
            close(env.out.final_obs[15], -0.01),
            "{}",
            env.out.final_obs[15]
        );
    }

    #[test]
    fn a_pass_and_a_crash_in_one_step_report_both() {
        // Absurdly fast, so that one step contains both: passes gate 0 at gate height in the
        // first substep, then ends the step on the floor (-100 m/s is 2 m in 0.02 s).
        let (params, race) = (test_params(), test_race_config());
        let mut env = flying(
            &params,
            &race,
            Vec3::new(4.99, 0.0, 2.0),
            Vec3::new(10.0, 0.0, -100.0),
            0,
        );
        env.step_race(&params, &race, hover_action(&params));
        assert_eq!(env.out.gates_passed, 1);
        assert_eq!(env.out.cause, CAUSE_ALTITUDE);
        assert_eq!(f64::from(env.out.reward_terms[1]), race.weight_gate);
        assert_eq!(f64::from(env.out.reward_terms[4]), -race.crash_penalty);
    }

    #[test]
    fn when_an_episode_ends_the_environment_resets_and_final_obs_keeps_the_last_observation() {
        let (params, race) = (test_params(), test_race_config());
        let mut env = flying(
            &params,
            &race,
            Vec3::new(4.95, 0.5, 2.0),
            Vec3::new(10.0, 0.0, 0.0),
            0,
        );
        env.step_race(&params, &race, [0.2, 0.0, 0.0, 0.0]);
        assert!(env.out.terminated);
        // obs: the first observation of a fresh episode, previous action zero, counters reset.
        assert_eq!(&env.out.obs[39..43], &[0.0, 0.0, 0.0, 0.0]);
        assert_eq!(env.steps, 0);
        assert_eq!(env.steps_since_gate, 0);
        assert_eq!(env.prev_action, [0.0; 4]);
        // final_obs: the end of the old episode, with the action just taken as the previous action.
        assert!(close(env.out.final_obs[39], 0.2));
        // The new episode starts at a spawn point (a speed of at most 8 m/s toward its target gate).
        assert!(env.state.vel_w.norm() <= race.start_max_speed + 1e-9);
        assert_ne!(env.out.final_obs[..43], env.out.obs[..43]);
    }

    #[test]
    fn actions_outside_minus_one_to_one_are_clipped_like_the_physics_does() {
        let (params, race) = (test_params(), test_race_config());
        let make = || flying(&params, &race, quiet_spot(), Vec3::ZERO, 0);
        let (mut wild, mut clipped) = (make(), make());
        wild.step_race(&params, &race, [5.0, -9.0, 2.0, -1.5]);
        clipped.step_race(&params, &race, [1.0, -1.0, 1.0, -1.0]);
        assert_eq!(wild.state, clipped.state);
        assert_eq!(wild.out.reward, clipped.out.reward);
        assert_eq!(&wild.out.obs[39..43], &[1.0, -1.0, 1.0, -1.0]);
    }

    // ----- resets: training -----

    /// Distance from `p` to the segment from `a` to `b`.
    fn distance_to_segment(p: Vec3, a: Vec3, b: Vec3) -> f64 {
        let ab = b - a;
        let t = ((p - a).dot(ab) / ab.dot(ab)).clamp(0.0, 1.0);
        (p - (a + ab * t)).norm()
    }

    #[test]
    fn training_resets_follow_the_ranges_in_the_config() {
        let (params, race) = (test_params(), test_race_config());
        let mut env = Env::new(State::level_at(Vec3::ZERO, 1.0), 42);
        let mut seen_targets = [false; 4];
        for _ in 0..3000 {
            env.reset_race(&params, &race);
            let s = env.state;
            let target = env.target_gate;
            seen_targets[target] = true;
            let (c_prev, c_target) = (
                race.track.gates[(target + 3) % 4].center_w,
                race.track.gates[target].center_w,
            );
            // On the segment between fractions 0.1 and 0.6 of the way, give or take 0.5 m of noise.
            let near = c_prev + (c_target - c_prev) * 0.1;
            let far = c_prev + (c_target - c_prev) * 0.6;
            assert!(distance_to_segment(s.pos_w, near, far) <= 0.5 + 1e-9);
            assert!(s.pos_w.z >= race.start_min_altitude);
            // Tilt up to 0.2 rad.
            let tilt = s.quat.to_rotation_matrix().rows[2][2]
                .clamp(-1.0, 1.0)
                .acos();
            assert!(tilt <= 0.2 + 1e-9, "tilt {tilt}");
            // Forward speed 0 to 8 m/s, toward the target gate's centre from the spawn point.
            assert!(s.vel_w.norm() <= race.start_max_speed + 1e-9);
            assert_eq!(s.omega_b, Vec3::ZERO);
            assert_eq!(s.thrust, [params.mass * params.gravity / 4.0; 4]);
            assert!(s.validate().is_ok());
            assert_eq!(
                (env.steps, env.steps_since_gate, env.prev_action),
                (0, 0, [0.0; 4])
            );
        }
        assert_eq!(
            seen_targets, [true; 4],
            "every gate should be picked as a start target"
        );
    }

    #[test]
    fn a_training_start_flies_toward_its_target_gate_and_faces_it() {
        let (params, mut race) = (test_params(), test_race_config());
        race.start_position_noise = 0.0;
        race.start_yaw_noise = 0.0;
        race.start_max_tilt = 0.0;
        race.start_max_speed = 8.0;
        let mut env = Env::new(State::level_at(Vec3::ZERO, 1.0), 3);
        for _ in 0..200 {
            env.reset_race(&params, &race);
            let target_center = race.track.gates[env.target_gate].center_w;
            let to_gate = target_center - env.state.pos_w;
            let heading = to_gate.y.atan2(to_gate.x);
            // The body x axis, in the world frame, points along the heading (no tilt, no yaw noise).
            let facing = env
                .state
                .quat
                .rotate_body_to_world(Vec3::new(1.0, 0.0, 0.0));
            assert!((facing.y.atan2(facing.x) - heading).abs() < 1e-9);
            // The velocity points at the gate centre.
            let speed = env.state.vel_w.norm();
            if speed > 1e-6 {
                let along = env.state.vel_w.dot(to_gate / to_gate.norm()) / speed;
                assert!(
                    (along - 1.0).abs() < 1e-9,
                    "velocity is not toward the gate: {along}"
                );
            }
        }
    }

    #[test]
    fn the_yaw_noise_stays_within_its_limit() {
        let (params, mut race) = (test_params(), test_race_config());
        race.start_max_tilt = 0.0;
        race.start_position_noise = 0.0;
        let mut env = Env::new(State::level_at(Vec3::ZERO, 1.0), 8);
        let mut widest: f64 = 0.0;
        for _ in 0..500 {
            env.reset_race(&params, &race);
            let to_gate = race.track.gates[env.target_gate].center_w - env.state.pos_w;
            let facing = env
                .state
                .quat
                .rotate_body_to_world(Vec3::new(1.0, 0.0, 0.0));
            let mut off = facing.y.atan2(facing.x) - to_gate.y.atan2(to_gate.x);
            off = (off + std::f64::consts::PI).rem_euclid(TAU) - std::f64::consts::PI; // wrap to [-pi, pi)
            assert!(off.abs() <= 0.3 + 1e-9, "yaw off by {off}");
            widest = widest.max(off.abs());
        }
        assert!(
            widest > 0.2,
            "the yaw noise should actually vary, widest {widest}"
        );
    }

    #[test]
    fn stacked_gates_spawn_beyond_the_previous_gate_along_its_pass_direction() {
        // Gate 0 at (5, 0, 2) facing +x; gate 1 directly above it at (5, 0, 4): stacked.
        let (params, mut race) = (test_params(), test_race_config());
        let gates = vec![
            gate_facing_x(Vec3::new(5.0, 0.0, 2.0)),
            Gate::new(
                Vec3::new(5.0, 0.0, 4.0),
                Quat::new(0.0, 0.0, 0.0, 1.0),
                1.0,
                0.15,
            ), // faces -x
        ];
        race.track = Track::new(gates, 1.0, 0.15).unwrap();
        race.start_position_noise = 0.0;
        let mut env = Env::new(State::level_at(Vec3::ZERO, 1.0), 4);
        let mut seen = 0;
        for _ in 0..400 {
            env.reset_race(&params, &race);
            if env.target_gate == 1 {
                // Previous gate is gate 0 (facing +x): spawn 0.5 to 2.0 m ahead of it, at its height.
                let beyond = env.state.pos_w.x - 5.0;
                assert!(
                    (0.5 - 1e-9..=2.0 + 1e-9).contains(&beyond),
                    "beyond {beyond}"
                );
                assert!((env.state.pos_w.z - 2.0).abs() < 1e-9);
                seen += 1;
            } else {
                // Previous gate is gate 1 (facing -x): spawn 0.5 to 2.0 m on the -x side of it.
                let beyond = 5.0 - env.state.pos_w.x;
                assert!(
                    (0.5 - 1e-9..=2.0 + 1e-9).contains(&beyond),
                    "beyond {beyond}"
                );
                assert!((env.state.pos_w.z - 4.0).abs() < 1e-9);
            }
        }
        assert!(seen > 100);
    }

    #[test]
    fn the_position_noise_really_moves_the_spawn_point_off_the_line_between_the_gates() {
        // The ranges test only checks the noise is not too big. This checks it is there: with 0.5 m
        // of noise, a good share of spawn points are well off the line (a uniform ball of radius
        // 0.5 has a mean distance of 0.375 m from its centre, less when measured to a segment).
        let (params, race) = (test_params(), test_race_config());
        let mut env = Env::new(State::level_at(Vec3::ZERO, 1.0), 12);
        let mut total_distance = 0.0;
        let mut farthest: f64 = 0.0;
        for _ in 0..1000 {
            env.reset_race(&params, &race);
            let target = env.target_gate;
            let c_prev = race.track.gates[(target + 3) % 4].center_w;
            let c_target = race.track.gates[target].center_w;
            let off_line = distance_to_segment(
                env.state.pos_w,
                c_prev + (c_target - c_prev) * 0.1,
                c_prev + (c_target - c_prev) * 0.6,
            );
            total_distance += off_line;
            farthest = farthest.max(off_line);
        }
        assert!(
            total_distance / 1000.0 > 0.15,
            "mean {}",
            total_distance / 1000.0
        );
        assert!(farthest > 0.4, "farthest {farthest}");
    }

    #[test]
    fn a_gate_ending_wins_over_the_ground_check_in_the_same_step() {
        // A gate low to the ground (centre 0.6 m up) whose frame reaches below the 0.1 m limit.
        // The drone hits its frame at 0.05 m: the frame hit came first in time, and it is the
        // cause reported, not the altitude that the drone also ends the step with.
        let (params, mut race) = (test_params(), test_race_config());
        race.track = Track::new(vec![gate_facing_x(Vec3::new(5.0, 0.0, 0.6))], 1.0, 0.15).unwrap();
        let mut env = flying(
            &params,
            &race,
            Vec3::new(4.95, 0.0, 0.05),
            Vec3::new(10.0, 0.0, 0.0),
            0,
        );
        env.step_race(&params, &race, hover_action(&params));
        assert!(env.out.terminated);
        assert_eq!(env.out.cause, CAUSE_FRAME_HIT); // m = 0.55 is in the frame band (0.35, 0.80]
    }

    #[test]
    fn the_same_seed_gives_the_same_training_resets_and_another_seed_does_not() {
        let (params, race) = (test_params(), test_race_config());
        let start = |seed: u64| {
            let mut env = Env::new(State::level_at(Vec3::ZERO, 1.0), seed);
            env.reset_race(&params, &race);
            (env.state, env.target_gate)
        };
        assert_eq!(start(7), start(7));
        assert_ne!(start(7), start(8));
    }

    #[test]
    fn the_first_observation_after_a_reset_matches_the_state_and_a_zero_previous_action() {
        let (params, race) = (test_params(), test_race_config());
        let mut env = Env::new(State::level_at(Vec3::ZERO, 1.0), 9);
        env.reset_race(&params, &race);
        assert_eq!(
            &env.out.obs[..RACE_OBS_DIM],
            &race_observation(&env.state, &race.track, env.target_gate, &[0.0; 4], &[])[..]
        );
    }

    // ----- resets: evaluation -----

    #[test]
    fn with_no_start_line_fraction_training_resets_are_exactly_what_they_were_before() {
        // The mixture is off by default, and then no random number is spent on choosing between the two kinds of start.
        let (params, race) = (test_params(), test_race_config());
        assert_eq!(race.start_line_fraction, 0.0);
        let mut through_reset = Env::new(State::level_at(Vec3::ZERO, 1.0), 31);
        let mut direct = Env::new(State::level_at(Vec3::ZERO, 1.0), 31);
        for _ in 0..50 {
            through_reset.reset_race(&params, &race);
            direct.reset_race_random_gate(&params, &race);
            assert_eq!(
                (through_reset.state, through_reset.target_gate),
                (direct.state, direct.target_gate)
            );
        }
    }

    #[test]
    fn a_start_line_fraction_of_one_makes_every_training_reset_a_start_line_start() {
        let (params, mut race) = (test_params(), test_race_config());
        race.start_line_fraction = 1.0;
        let mut env = Env::new(State::level_at(Vec3::ZERO, 1.0), 32);
        for _ in 0..50 {
            env.reset_race(&params, &race); // the mode is still RandomGate
            assert_eq!(env.state.pos_w, Vec3::new(2.0, 0.0, 2.0)); // 3 m before gate 0 at (5, 0, 2)
            assert_eq!(env.state.vel_w, Vec3::ZERO);
            assert_eq!(env.target_gate, 0);
        }
    }

    #[test]
    fn a_start_line_fraction_mixes_about_that_share_of_start_line_starts_into_the_random_ones() {
        let (params, mut race) = (test_params(), test_race_config());
        race.start_line_fraction = 0.3;
        let mut env = Env::new(State::level_at(Vec3::ZERO, 1.0), 33);
        let mut from_line = 0;
        let total = 4000;
        for _ in 0..total {
            env.reset_race(&params, &race);
            // A random start has a random position and speed, so it is never exactly this one.
            if env.state.pos_w == Vec3::new(2.0, 0.0, 2.0) && env.state.vel_w == Vec3::ZERO {
                from_line += 1;
            }
        }
        let share = f64::from(from_line) / f64::from(total);
        assert!((0.27..=0.33).contains(&share), "share {share}");
    }

    #[test]
    fn the_mixed_in_start_line_starts_use_the_start_line_noise_of_the_config() {
        let (params, mut race) = (test_params(), test_race_config());
        race.start_line_fraction = 1.0;
        race.line_position_noise = 0.1;
        let mut env = Env::new(State::level_at(Vec3::ZERO, 1.0), 34);
        let mut moved = false;
        for _ in 0..100 {
            env.reset_race(&params, &race);
            let offset = (env.state.pos_w - Vec3::new(2.0, 0.0, 2.0)).norm();
            assert!(offset <= 0.1 + 1e-12);
            moved |= offset > 1e-6;
        }
        assert!(moved);
    }

    #[test]
    fn a_start_line_fraction_outside_zero_to_one_is_rejected() {
        let params = test_params();
        for bad in [-0.1, 1.5, f64::NAN, f64::INFINITY] {
            let mut race = test_race_config();
            race.start_line_fraction = bad;
            let err = race.validate(&params).unwrap_err();
            assert!(err.contains("start_line_fraction"), "{err}");
        }
    }

    #[test]
    fn the_start_line_is_at_rest_three_metres_before_gate_zero() {
        let (params, mut race) = (test_params(), test_race_config());
        race.start = StartMode::StartLine;
        let mut env = Env::new(State::level_at(Vec3::ZERO, 1.0), 5);
        for _ in 0..5 {
            env.reset_race(&params, &race);
            // Gate 0 is at (5, 0, 2) facing +x, so the start is (2, 0, 2), level, facing +x.
            assert_eq!(env.state.pos_w, Vec3::new(2.0, 0.0, 2.0));
            assert_eq!(env.state.vel_w, Vec3::ZERO);
            assert_eq!(env.state.omega_b, Vec3::ZERO);
            assert_eq!(env.state.quat, Quat::IDENTITY);
            assert_eq!(env.target_gate, 0);
            assert_eq!(env.state.thrust, [params.mass * params.gravity / 4.0; 4]);
        }
    }

    #[test]
    fn the_start_line_faces_the_way_gate_zero_faces() {
        // Gate 1 of the square faces +y; make a track whose gate 0 faces +y and check the yaw.
        let (params, mut race) = (test_params(), test_race_config());
        let half = 0.5_f64.sqrt();
        race.track = Track::new(
            vec![Gate::new(
                Vec3::new(0.0, 5.0, 2.0),
                Quat::new(half, 0.0, 0.0, half),
                1.0,
                0.15,
            )],
            1.0,
            0.15,
        )
        .unwrap();
        race.start = StartMode::StartLine;
        let mut env = Env::new(State::level_at(Vec3::ZERO, 1.0), 5);
        env.reset_race(&params, &race);
        assert!((env.state.pos_w - Vec3::new(0.0, 2.0, 2.0)).norm() < 1e-12);
        let facing = env
            .state
            .quat
            .rotate_body_to_world(Vec3::new(1.0, 0.0, 0.0));
        assert!((facing - Vec3::new(0.0, 1.0, 0.0)).norm() < 1e-12);
    }

    #[test]
    fn start_line_noise_moves_the_start_within_its_limit() {
        let (params, mut race) = (test_params(), test_race_config());
        race.start = StartMode::StartLine;
        race.line_position_noise = 0.1;
        let mut env = Env::new(State::level_at(Vec3::ZERO, 1.0), 6);
        let mut moved = false;
        for _ in 0..100 {
            env.reset_race(&params, &race);
            let offset = (env.state.pos_w - Vec3::new(2.0, 0.0, 2.0)).norm();
            assert!(offset <= 0.1 + 1e-12);
            moved |= offset > 1e-6;
        }
        assert!(moved);
    }

    #[test]
    fn episodes_that_end_restart_from_the_start_line_in_evaluation_mode() {
        let (params, mut race) = (test_params(), test_race_config());
        race.start = StartMode::StartLine;
        let mut env = Env::new(State::level_at(Vec3::ZERO, 1.0), 6);
        env.reset_race(&params, &race);
        // Crash it: fall to the ground.
        env.state.pos_w = Vec3::new(4.0, 4.0, 0.2);
        env.state.vel_w = Vec3::new(0.0, 0.0, -10.0);
        env.step_race(&params, &race, hover_action(&params));
        assert!(env.out.terminated);
        assert_eq!(env.state.pos_w, Vec3::new(2.0, 0.0, 2.0));
        assert_eq!(env.target_gate, 0);
    }

    // ----- setting the state, and the config -----

    #[test]
    fn set_race_state_restarts_the_counters_and_sets_the_target() {
        let (params, race) = (test_params(), test_race_config());
        let mut env = flying(&params, &race, quiet_spot(), Vec3::ZERO, 0);
        for _ in 0..5 {
            env.step_race(&params, &race, hover_action(&params));
        }
        assert_eq!(env.steps, 5);
        let state = State::level_at(Vec3::new(1.0, 1.0, 2.0), 1.0);
        env.set_race_state(state, 2);
        assert_eq!(
            (env.steps, env.steps_since_gate, env.prev_action),
            (0, 0, [0.0; 4])
        );
        assert_eq!(env.target_gate, 2);
        assert_eq!(env.state, state);
    }

    #[test]
    fn the_test_config_is_valid_and_bad_values_are_rejected() {
        let params = test_params();
        assert!(test_race_config().validate(&params).is_ok());
        let reject = |change: fn(&mut RaceConfig), what: &str| {
            let mut race = test_race_config();
            change(&mut race);
            let err = race.validate(&params).unwrap_err();
            assert!(err.contains(what), "{err}");
        };
        reject(|r| r.max_seconds = 0.0, "max_seconds");
        reject(|r| r.no_gate_seconds = 0.0, "no_gate_seconds");
        reject(|r| r.max_altitude = 0.05, "max_altitude");
        reject(|r| r.start_min_fraction = 0.7, "min_fraction");
        reject(|r| r.start_max_fraction = 1.5, "max_fraction");
        reject(|r| r.stacked_beyond_max = 0.1, "stacked_beyond_max");
        reject(|r| r.start_max_tilt = 1.6, "max_tilt");
        reject(|r| r.start_position_noise = -1.0, "position_noise");
        reject(|r| r.weight_gate = f64::NAN, "reward.gate");
        reject(|r| r.line_distance = f64::INFINITY, "start_line_distance");
        reject(|r| r.randomization.delay_max_s = 0.05, "delay_max_ms");
        reject(|r| r.randomization.mass = 1.0, "randomization.mass");
    }

    // ----- milestone 7: randomized physics, command delay, shifted gates, observation noise -----

    /// The handoff's training ranges (scale 1), with the gates not visible.
    fn training_randomization() -> Randomization {
        Randomization {
            mass: 0.10,
            inertia: 0.10,
            thrust_max: 0.10,
            time_constant: 0.20,
            drag_max: 2.0,
            delay_max_s: 0.020,
            gate_shift: 0.10,
            gates_visible: false,
            noise_velocity: 0.05,
            noise_rates: 0.02,
            noise_corners: 0.02,
        }
    }

    #[test]
    fn a_gate_that_really_is_shifted_is_tested_where_it_really_is() {
        let (params, race) = (test_params(), test_race_config());
        // Gate 0 is configured at y = 0 (centre line) but really 0.5 m to the left. Flying through y = 0
        // is now 0.5 m from the real centre line: in the frame band (0.35, 0.8], not through the opening.
        let mut env = flying(
            &params,
            &race,
            Vec3::new(4.95, 0.0, 2.0),
            Vec3::new(10.0, 0.0, 0.0),
            0,
        );
        env.perturbation.gate_shift_w[0] = Vec3::new(0.0, 0.5, 0.0);
        env.step_race(&params, &race, hover_action(&params));
        assert_eq!(env.out.cause, CAUSE_FRAME_HIT);
        assert_eq!(env.out.gates_passed, 0);
    }

    #[test]
    fn flying_through_the_middle_of_a_shifted_gate_is_a_pass() {
        let (params, race) = (test_params(), test_race_config());
        let mut env = flying(
            &params,
            &race,
            Vec3::new(4.95, 0.5, 2.0),
            Vec3::new(10.0, 0.0, 0.0),
            0,
        );
        env.perturbation.gate_shift_w[0] = Vec3::new(0.0, 0.5, 0.0);
        env.step_race(&params, &race, hover_action(&params));
        assert_eq!(env.out.gates_passed, 1);
        assert_eq!(env.out.cause, CAUSE_NONE);
    }

    #[test]
    fn a_shift_along_the_pass_direction_moves_where_the_gate_plane_is() {
        let (params, race) = (test_params(), test_race_config());
        // Gate 0 really stands 1 m further on (x = 6): from 4.95 at 10 m/s one step (0.2 m) does not reach it ...
        let mut env = flying(
            &params,
            &race,
            Vec3::new(4.95, 0.0, 2.0),
            Vec3::new(10.0, 0.0, 0.0),
            0,
        );
        env.perturbation.gate_shift_w[0] = Vec3::new(1.0, 0.0, 0.0);
        env.step_race(&params, &race, hover_action(&params));
        assert_eq!(env.out.gates_passed, 0);
        // ... and with the shift the other way (x = 4.9, already behind the drone) it never crosses it either.
        let mut env = flying(
            &params,
            &race,
            Vec3::new(4.95, 0.0, 2.0),
            Vec3::new(10.0, 0.0, 0.0),
            0,
        );
        env.perturbation.gate_shift_w[0] = Vec3::new(-0.1, 0.0, 0.0);
        env.step_race(&params, &race, hover_action(&params));
        assert_eq!(env.out.gates_passed, 0);
    }

    #[test]
    fn the_progress_reward_measures_the_distance_to_the_real_gate() {
        let (params, race) = (test_params(), test_race_config());
        let shift = Vec3::new(0.0, 2.0, 0.0);
        let start = Vec3::new(2.0, 0.0, 2.0);
        let mut env = flying(&params, &race, start, Vec3::new(5.0, 0.0, 0.0), 0);
        env.perturbation.gate_shift_w[0] = shift;
        env.step_race(&params, &race, hover_action(&params));
        let real_center = race.track.gates[0].center_w + shift;
        let gained = (start - real_center).norm() - (env.state.pos_w - real_center).norm();
        assert!(
            gained > 0.0 && gained < 0.1,
            "moving +x toward a gate 2 m to the left gains a little"
        );
        assert_eq!(
            f64::from(env.out.reward_terms[0]),
            f64::from((race.weight_progress * gained) as f32)
        );
    }

    #[test]
    fn with_gates_not_visible_the_observation_shows_the_configured_corners() {
        let (params, mut race) = (test_params(), test_race_config());
        let mut env = flying(&params, &race, Vec3::new(3.0, 0.0, 2.0), Vec3::ZERO, 0);
        env.perturbation.gate_shift_w[0] = Vec3::new(0.0, 0.3, 0.0);
        race.randomization.gates_visible = false;
        let obs = env.observe(&race);
        let corner_w = race.track.corners_w(0)[0];
        // A level drone has the identity rotation, so a corner in the body frame is corner - position.
        assert!(close(obs[15], corner_w.x - 3.0));
        assert!(close(obs[16], corner_w.y));
        assert!(close(obs[17], corner_w.z - 2.0));
    }

    #[test]
    fn with_gates_visible_the_observation_shows_the_shifted_corners() {
        let (params, mut race) = (test_params(), test_race_config());
        let mut env = flying(&params, &race, Vec3::new(3.0, 0.0, 2.0), Vec3::ZERO, 0);
        env.perturbation.gate_shift_w[0] = Vec3::new(0.0, 0.3, 0.1);
        race.randomization.gates_visible = true;
        let obs = env.observe(&race);
        let corner_w = race.track.corners_w(0)[0];
        assert!(close(obs[15], corner_w.x - 3.0));
        assert!(close(obs[16], corner_w.y + 0.3));
        assert!(close(obs[17], corner_w.z + 0.1 - 2.0));
        // The gate after it (gate 1) was not shifted.
        let next_w = race.track.corners_w(1)[0];
        assert!(close(obs[27], next_w.x - 3.0) && close(obs[28], next_w.y));
    }

    #[test]
    fn observation_noise_goes_on_velocity_rates_and_corners_and_nowhere_else() {
        let (params, mut race) = (test_params(), test_race_config());
        race.randomization = training_randomization();
        let mut env = flying(
            &params,
            &race,
            Vec3::new(3.0, 0.0, 2.0),
            Vec3::new(1.0, 0.0, 0.0),
            0,
        );
        env.state.omega_b = Vec3::new(0.1, 0.0, 0.0);
        env.prev_action = [0.1, -0.2, 0.3, -0.4];
        let exact = race_observation(&env.state, &race.track, 0, &env.prev_action, &[]);
        let draws = 4000;
        let (mut sum_sq_velocity, mut sum_sq_rates, mut sum_sq_corners, mut sum_sq_next_corners) =
            (0.0, 0.0, 0.0, 0.0);
        for _ in 0..draws {
            let obs = env.observe(&race);
            assert_eq!(
                &obs[3..12],
                &exact[3..12],
                "the rotation matrix stays exact"
            );
            assert_eq!(
                &obs[39..43],
                &exact[39..43],
                "the previous action stays exact"
            );
            sum_sq_velocity += (f64::from(obs[0]) - f64::from(exact[0])).powi(2);
            sum_sq_rates += (f64::from(obs[12]) - f64::from(exact[12])).powi(2);
            // A corner of the gate after the target (the second gate in the observation) as well as of the target.
            sum_sq_corners += (f64::from(obs[20]) - f64::from(exact[20])).powi(2);
            sum_sq_next_corners += (f64::from(obs[30]) - f64::from(exact[30])).powi(2);
        }
        let std = |sum_sq: f64| (sum_sq / f64::from(draws)).sqrt();
        assert!(
            (std(sum_sq_velocity) - 0.05).abs() < 0.004,
            "velocity {}",
            std(sum_sq_velocity)
        );
        assert!(
            (std(sum_sq_rates) - 0.02).abs() < 0.002,
            "rates {}",
            std(sum_sq_rates)
        );
        assert!(
            (std(sum_sq_corners) - 0.02).abs() < 0.002,
            "corners {}",
            std(sum_sq_corners)
        );
        assert!(
            (std(sum_sq_next_corners) - 0.02).abs() < 0.002,
            "corners of the gate after the target {}",
            std(sum_sq_next_corners)
        );
    }

    #[test]
    fn the_final_observation_of_an_episode_carries_the_noise_too() {
        let (params, mut race) = (test_params(), test_race_config());
        race.randomization = training_randomization();
        race.randomization.noise_velocity = 5.0; // huge, so that it cannot be mistaken for the exact value
        // A frame hit ends the episode in this step.
        let mut env = flying(
            &params,
            &race,
            Vec3::new(4.95, 0.5, 2.0),
            Vec3::new(10.0, 0.0, 0.0),
            0,
        );
        env.step_race(&params, &race, hover_action(&params));
        assert!(env.out.terminated);
        let exact_velocity_x = env.state.vel_w.x; // not exact in the body frame, but near 10 either way
        assert!((f64::from(env.out.final_obs[0]) - exact_velocity_x).abs() > 1e-3);
    }

    #[test]
    fn a_delay_of_five_substeps_flies_five_on_the_previous_action_then_five_on_the_new_one() {
        let (params, race) = (test_params(), test_race_config());
        let mut env = flying(&params, &race, quiet_spot(), Vec3::ZERO, 0);
        env.perturbation.delay_substeps = 5;
        let (first, second) = ([0.2, 0.3, -0.1, 0.0], [-0.1, -0.4, 0.2, 0.1]);
        env.step_race(&params, &race, first);
        let mut expected = env.state;
        env.step_race(&params, &race, second);
        let (t1, w1) = action_to_commands(&params, first);
        let (t2, w2) = action_to_commands(&params, second);
        for k in 0..10 {
            let (t, w) = if k < 5 { (t1, w1) } else { (t2, w2) };
            expected = physics_substep(&params, &expected, t, w, params.dt());
        }
        assert_eq!(env.state, expected);
    }

    #[test]
    fn with_a_delay_of_exactly_one_policy_step_every_step_flies_the_previous_action() {
        let (params, race) = (test_params(), test_race_config());
        let mut env = flying(&params, &race, quiet_spot(), Vec3::ZERO, 0);
        env.perturbation.delay_substeps = 10; // exactly one policy step (10 substeps)
        let (a1, a2, a3) = (
            [0.1, 0.2, 0.0, 0.0],
            [0.0, -0.2, 0.1, 0.0],
            [-0.1, 0.0, 0.0, 0.2],
        );
        env.step_race(&params, &race, a1);
        let before_second = env.state;
        env.step_race(&params, &race, a2);
        assert_eq!(
            env.state,
            policy_step(&params, &before_second, a1),
            "step 2 flies action 1"
        );
        let before_third = env.state;
        env.step_race(&params, &race, a3);
        assert_eq!(
            env.state,
            policy_step(&params, &before_third, a2),
            "step 3 flies action 2"
        );
    }

    #[test]
    fn with_a_delay_of_one_policy_step_the_first_step_flies_on_hover() {
        let (params, race) = (test_params(), test_race_config());
        let mut env = flying(&params, &race, quiet_spot(), Vec3::ZERO, 0);
        env.perturbation.delay_substeps = 10;
        let start = env.state;
        env.step_race(&params, &race, [1.0, 1.0, 1.0, 1.0]); // an extreme first action that must not be felt yet
        assert_eq!(
            env.state,
            policy_step(&params, &start, hover_action(&params))
        );
    }

    #[test]
    fn with_a_delay_of_two_policy_steps_the_third_step_flies_the_first_action() {
        let (params, race) = (test_params(), test_race_config());
        let mut env = flying(&params, &race, quiet_spot(), Vec3::ZERO, 0);
        env.perturbation.delay_substeps = 20;
        let (a1, a2, a3) = (
            [0.1, 0.2, 0.0, 0.0],
            [0.0, -0.2, 0.1, 0.0],
            [-0.1, 0.0, 0.0, 0.2],
        );
        env.step_race(&params, &race, a1);
        env.step_race(&params, &race, a2);
        let before_third = env.state;
        env.step_race(&params, &race, a3);
        assert_eq!(env.state, policy_step(&params, &before_third, a1));
    }

    #[test]
    fn the_real_drone_is_flown_while_the_controller_believes_the_nominal_one() {
        let (params, race) = (test_params(), test_race_config());
        let mut env = flying(&params, &race, quiet_spot(), Vec3::ZERO, 0);
        env.perturbation = Perturbation {
            mass: 1.1,
            inertia: 0.9,
            thrust_max: 0.95,
            time_constant: 1.2,
            drag: Some(1.0),
            ..Perturbation::nominal()
        };
        let actual = env.perturbation.apply(&params);
        let start = env.state;
        let action = [0.05, 0.4, -0.3, 0.2];
        env.step_race(&params, &race, action);

        let (thrust_cmd, omega_cmd_b) = action_to_commands(&params, action); // the nominal action mapping
        let mut expected = start;
        for _ in 0..10 {
            expected = crate::dynamics::physics_substep_with_controller(
                &actual,
                &params,
                &expected,
                thrust_cmd,
                omega_cmd_b,
                params.dt(),
            );
        }
        assert_eq!(env.state, expected);
        assert_ne!(
            env.state,
            policy_step(&params, &start, action),
            "the real drone must differ from the nominal one"
        );
    }

    #[test]
    fn a_reset_draws_a_new_perturbation_and_starts_the_motors_at_that_drones_hover_thrust() {
        let (params, mut race) = (test_params(), test_race_config());
        race.randomization = training_randomization();
        let mut env = Env::new(State::level_at(Vec3::ZERO, 1.0), 9);
        let mut masses = Vec::new();
        for _ in 0..5 {
            env.reset_race(&params, &race);
            let actual = env.perturbation.apply(&params);
            let hover = actual.mass * actual.gravity / 4.0;
            assert!(env.state.thrust.iter().all(|f| (f - hover).abs() < 1e-12));
            masses.push(env.perturbation.mass);
        }
        masses.dedup();
        assert_eq!(masses.len(), 5, "every episode draws its own mass");
    }

    #[test]
    fn with_randomization_off_every_reset_is_nominal() {
        let (params, race) = (test_params(), test_race_config());
        let mut env = Env::new(State::level_at(Vec3::ZERO, 1.0), 9);
        for _ in 0..3 {
            env.reset_race(&params, &race);
            assert_eq!(env.perturbation, Perturbation::nominal());
        }
    }

    #[test]
    fn set_race_state_keeps_the_physics_the_episode_drew() {
        let (params, mut race) = (test_params(), test_race_config());
        race.randomization = training_randomization();
        let mut env = Env::new(State::level_at(Vec3::ZERO, 1.0), 4);
        env.reset_race(&params, &race);
        let drawn = env.perturbation.clone();
        env.set_race_state(State::level_at(quiet_spot(), 1.0), 2);
        assert_eq!(env.perturbation, drawn);
    }
}
