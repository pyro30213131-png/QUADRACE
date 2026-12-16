//! Domain randomization and observation noise (milestone 7, handoff section 8).
//!
//! At the start of every racing episode the environment draws a `Perturbation`: how far this
//! episode's drone is from the nominal one (mass, inertia, maximum thrust, motor lag, drag), how
//! late its commands arrive, and how far each gate really is from where the track file says. The
//! step functions then fly the real drone, while the action mapping and the rate controller keep
//! using the nominal numbers, as an onboard controller that has not been told would.
//!
//! The ranges come from a `Randomization`, read from the `randomization:` section of the track
//! file and already multiplied by its `scale` (0 switches everything off, 1 is the handoff's
//! training width, 1.5 is the held-out width). When a range is 0 nothing is drawn for it, so a
//! run with randomization off uses exactly the random numbers it always did.
//!
//! Nothing here allocates on the heap.

use std::f64::consts::TAU;

use rand::RngExt;
use rand_pcg::Pcg64Mcg;

use crate::math::Vec3;
use crate::params::DroneParams;

/// Most gates whose position can be randomized. A fixed-size array keeps `Env` free of heap
/// allocation while stepping (a track has at most 255 gates; the real ones have 7 and 8).
pub const MAX_SHIFTED_GATES: usize = 32;

/// How wide each randomized quantity is, as read from the config (all 0 when off).
#[derive(Clone, Debug, PartialEq)]
pub struct Randomization {
    pub mass: f64,           // +- fraction of the nominal mass
    pub inertia: f64,        // +- fraction, one factor for all three diagonal entries
    pub thrust_max: f64,     // +- fraction of the motors' maximum thrust
    pub time_constant: f64,  // +- fraction of the motor time constant
    pub drag_max: f64, // drag is the nominal drag times a draw from 0 to this (0: not randomized)
    pub delay_max_s: f64, // the action delay is a whole number of substeps, from 0 up to this long
    pub gate_shift: f64, // m, each gate moves by up to this much along each axis
    pub gates_visible: bool, // true: the observation shows the shifted gates; false: the nominal ones
    pub noise_velocity: f64, // m/s, standard deviation added to the observed velocity
    pub noise_rates: f64,    // rad/s, standard deviation added to the observed body rates
    pub noise_corners: f64, // m, standard deviation added to each coordinate of each observed corner
}

impl Randomization {
    /// Everything off: the nominal drone, no delay, exact observations.
    pub fn off() -> Randomization {
        Randomization {
            mass: 0.0,
            inertia: 0.0,
            thrust_max: 0.0,
            time_constant: 0.0,
            drag_max: 0.0,
            delay_max_s: 0.0,
            gate_shift: 0.0,
            gates_visible: false,
            noise_velocity: 0.0,
            noise_rates: 0.0,
            noise_corners: 0.0,
        }
    }

    /// The longest action delay in physics substeps (20 ms at 500 Hz is 10).
    pub fn max_delay_substeps(&self, params: &DroneParams) -> usize {
        (self.delay_max_s * params.physics_hz).round() as usize
    }

    /// Check the ranges make sense, so a bad config fails with a message instead of misbehaving.
    pub fn validate(&self, params: &DroneParams, gate_count: usize) -> Result<(), String> {
        for (name, value) in [
            ("mass", self.mass),
            ("inertia", self.inertia),
            ("thrust_max", self.thrust_max),
            ("time_constant", self.time_constant),
        ] {
            if !(value.is_finite() && (0.0..1.0).contains(&value)) {
                return Err(format!(
                    "track_cfg: randomization.{name} (after scaling) must be a fraction from 0 up to 1, got {value}"
                ));
            }
        }
        for (name, value) in [
            ("drag_max", self.drag_max),
            ("delay_max_ms", self.delay_max_s * 1000.0),
            ("gate_shift", self.gate_shift),
            ("noise_velocity", self.noise_velocity),
            ("noise_rates", self.noise_rates),
            ("noise_corners", self.noise_corners),
        ] {
            if !(value.is_finite() && value >= 0.0) {
                return Err(format!(
                    "track_cfg: randomization.{name} (after scaling) must be a number >= 0, got {value}"
                ));
            }
        }
        // The delayed commands come from the last two policy steps, so a delay can be at most two steps long.
        let longest = 2 * params.substeps_per_action();
        if self.max_delay_substeps(params) > longest {
            return Err(format!(
                "track_cfg: randomization.delay_max_ms (after scaling) allows {} physics substeps, but at most {longest} (two policy steps) are supported",
                self.max_delay_substeps(params)
            ));
        }
        if self.gate_shift > 0.0 && gate_count > MAX_SHIFTED_GATES {
            return Err(format!(
                "track_cfg: randomization.gate_shift supports at most {MAX_SHIFTED_GATES} gates, the track has {gate_count}"
            ));
        }
        Ok(())
    }

    /// Whether any observation noise is switched on.
    pub fn has_noise(&self) -> bool {
        self.noise_velocity > 0.0 || self.noise_rates > 0.0 || self.noise_corners > 0.0
    }
}

/// What this episode's draw changed. `NOMINAL` (all factors 1, no delay, no shift) is the drone and
/// track exactly as configured.
#[derive(Clone, Debug, PartialEq)]
pub struct Perturbation {
    pub mass: f64,                               // factor on the mass
    pub inertia: f64,                            // factor on the inertia diagonal
    pub thrust_max: f64,                         // factor on the motors' maximum thrust
    pub time_constant: f64,                      // factor on the motor time constant
    pub drag: Option<f64>, // factor on the nominal drag; None leaves drag as configured
    pub delay_substeps: usize, // physics substeps a command takes to reach the motors
    pub gate_shift_w: [Vec3; MAX_SHIFTED_GATES], // how far each gate really is from its configured place, world frame
}

impl Perturbation {
    pub fn nominal() -> Perturbation {
        Perturbation {
            mass: 1.0,
            inertia: 1.0,
            thrust_max: 1.0,
            time_constant: 1.0,
            drag: None,
            delay_substeps: 0,
            gate_shift_w: [Vec3::ZERO; MAX_SHIFTED_GATES],
        }
    }

    /// Draw an episode's perturbation. Draws in a fixed order (mass, inertia, thrust, motor lag,
    /// drag, delay, then each gate's x, y, z), and nothing for a range that is 0.
    pub fn sample(
        rng: &mut Pcg64Mcg,
        ranges: &Randomization,
        params: &DroneParams,
        gate_count: usize,
    ) -> Perturbation {
        let mut p = Perturbation::nominal();
        p.mass = one_plus_symmetric(rng, ranges.mass);
        p.inertia = one_plus_symmetric(rng, ranges.inertia);
        p.thrust_max = one_plus_symmetric(rng, ranges.thrust_max);
        p.time_constant = one_plus_symmetric(rng, ranges.time_constant);
        if ranges.drag_max > 0.0 {
            p.drag = Some(rng.random_range(0.0..=ranges.drag_max));
        }
        let longest_delay = ranges.max_delay_substeps(params);
        if longest_delay > 0 {
            p.delay_substeps = rng.random_range(0..=longest_delay);
        }
        if ranges.gate_shift > 0.0 {
            for shift in p.gate_shift_w.iter_mut().take(gate_count) {
                let s = ranges.gate_shift;
                *shift = Vec3::new(
                    rng.random_range(-s..=s),
                    rng.random_range(-s..=s),
                    rng.random_range(-s..=s),
                );
            }
        }
        p
    }

    /// The drone of this episode: the nominal one with the drawn factors applied. Arm length, yaw
    /// torque coefficient, rate limits, rate gains and gravity never change.
    pub fn apply(&self, nominal: &DroneParams) -> DroneParams {
        let mut actual = nominal.clone();
        actual.mass = nominal.mass * self.mass;
        actual.inertia_diag_b = nominal.inertia_diag_b * self.inertia;
        actual.thrust_max = nominal.thrust_max * self.thrust_max;
        actual.motor_time_constant = nominal.motor_time_constant * self.time_constant;
        if let Some(factor) = self.drag {
            actual.drag_enabled = true;
            actual.drag_linear = nominal.drag_linear * factor;
        }
        actual
    }

    /// How far gate `gate` really is from its configured position (zero beyond the supported gates).
    pub fn gate_shift(&self, gate: usize) -> Vec3 {
        self.gate_shift_w.get(gate).copied().unwrap_or(Vec3::ZERO)
    }
}

/// `1 + u` with `u` uniform in `[-fraction, +fraction]`; exactly 1 (and no draw) for a fraction of 0.
fn one_plus_symmetric(rng: &mut Pcg64Mcg, fraction: f64) -> f64 {
    if fraction > 0.0 {
        1.0 + rng.random_range(-fraction..=fraction)
    } else {
        1.0
    }
}

/// The action that commands this episode's hover thrust (`T_cmd = m g`) and zero rates, through the
/// nominal action mapping. It is the command the drone is taken to have been flying on before its
/// first action, which only matters when the action delay is longer than 0.
pub fn hover_action(nominal: &DroneParams, actual: &DroneParams) -> [f64; 4] {
    let hover_thrust = actual.mass * actual.gravity;
    let a0 = 2.0 * hover_thrust / (4.0 * nominal.thrust_max) - 1.0;
    [a0.clamp(-1.0, 1.0), 0.0, 0.0, 0.0]
}

/// Two independent standard normal numbers, by the Box-Muller method from two uniform ones.
fn gaussian_pair(rng: &mut Pcg64Mcg) -> (f64, f64) {
    let u1 = 1.0 - rng.random::<f64>(); // in (0, 1], so the logarithm is finite
    let u2 = rng.random::<f64>();
    let radius = (-2.0 * u1.ln()).sqrt();
    let angle = TAU * u2;
    (radius * angle.cos(), radius * angle.sin())
}

/// Add independent Gaussian noise with standard deviation `sigma` to every value. Does nothing, and
/// draws nothing, for a `sigma` of 0.
pub fn add_noise(values: &mut [f32], sigma: f64, rng: &mut Pcg64Mcg) {
    if sigma <= 0.0 {
        return;
    }
    for pair in values.chunks_mut(2) {
        let (a, b) = gaussian_pair(rng);
        pair[0] += (sigma * a) as f32;
        if pair.len() == 2 {
            pair[1] += (sigma * b) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::test_params;
    use rand::SeedableRng;

    fn training_ranges() -> Randomization {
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
    fn nothing_is_drawn_when_every_range_is_zero() {
        let mut rng = Pcg64Mcg::seed_from_u64(7);
        let mut untouched = Pcg64Mcg::seed_from_u64(7);
        let p = Perturbation::sample(&mut rng, &Randomization::off(), &test_params(), 7);
        assert_eq!(p, Perturbation::nominal());
        assert_eq!(rng.random::<u64>(), untouched.random::<u64>()); // the stream did not move
    }

    #[test]
    fn nominal_perturbation_leaves_the_drone_bit_for_bit_alone() {
        let nominal = test_params();
        let actual = Perturbation::nominal().apply(&nominal);
        assert_eq!(actual.mass, nominal.mass);
        assert_eq!(actual.inertia_diag_b, nominal.inertia_diag_b);
        assert_eq!(actual.thrust_max, nominal.thrust_max);
        assert_eq!(actual.motor_time_constant, nominal.motor_time_constant);
        assert_eq!(actual.drag_enabled, nominal.drag_enabled);
        assert_eq!(actual.drag_linear, nominal.drag_linear);
    }

    #[test]
    fn draws_stay_inside_the_ranges_and_fill_them() {
        let ranges = training_ranges();
        let params = test_params();
        let mut rng = Pcg64Mcg::seed_from_u64(1);
        let (mut low, mut high) = ([f64::MAX; 6], [f64::MIN; 6]);
        let mut delays = [0_u32; 11];
        for _ in 0..20_000 {
            let p = Perturbation::sample(&mut rng, &ranges, &params, 7);
            let drawn = [
                p.mass,
                p.inertia,
                p.thrust_max,
                p.time_constant,
                p.drag.unwrap(),
                p.gate_shift_w[3].x,
            ];
            for (i, v) in drawn.iter().enumerate() {
                low[i] = low[i].min(*v);
                high[i] = high[i].max(*v);
            }
            delays[p.delay_substeps] += 1;
            assert!(p.delay_substeps <= 10);
            assert_eq!(p.gate_shift(7), Vec3::ZERO); // beyond the 7 gates: nothing
        }
        let expected = [
            (0.9, 1.1),
            (0.9, 1.1),
            (0.9, 1.1),
            (0.8, 1.2),
            (0.0, 2.0),
            (-0.1, 0.1),
        ];
        for (i, (lo, hi)) in expected.iter().enumerate() {
            assert!(
                low[i] >= *lo && high[i] <= *hi,
                "quantity {i} left its range"
            );
            assert!(
                low[i] < lo + 0.01 * (hi - lo) + 1e-9 && high[i] > hi - 0.01 * (hi - lo) - 1e-9,
                "quantity {i} did not fill its range"
            );
        }
        // Every whole number of substeps from 0 to 10 is drawn, about equally often (20,000 / 11 = 1,818 each).
        for (substeps, count) in delays.iter().enumerate() {
            assert!((1_600..=2_050).contains(count), "delay {substeps}: {count}");
        }
    }

    #[test]
    fn the_means_are_at_the_nominal_value() {
        let ranges = training_ranges();
        let params = test_params();
        let mut rng = Pcg64Mcg::seed_from_u64(2);
        let n = 20_000;
        let (mut mass, mut drag, mut delay) = (0.0, 0.0, 0.0);
        for _ in 0..n {
            let p = Perturbation::sample(&mut rng, &ranges, &params, 7);
            mass += p.mass;
            drag += p.drag.unwrap();
            delay += p.delay_substeps as f64;
        }
        assert!((mass / n as f64 - 1.0).abs() < 0.003);
        assert!((drag / n as f64 - 1.0).abs() < 0.02);
        assert!((delay / n as f64 - 5.0).abs() < 0.1);
    }

    #[test]
    fn a_zero_range_draws_nothing_for_that_quantity_only() {
        let mut ranges = Randomization::off();
        ranges.mass = 0.1;
        let mut rng = Pcg64Mcg::seed_from_u64(3);
        let mut reference = Pcg64Mcg::seed_from_u64(3);
        let p = Perturbation::sample(&mut rng, &ranges, &test_params(), 7);
        let expected_mass = 1.0 + reference.random_range(-0.1..=0.1);
        assert_eq!(p.mass, expected_mass);
        assert_eq!(
            (
                p.inertia,
                p.thrust_max,
                p.time_constant,
                p.drag,
                p.delay_substeps
            ),
            (1.0, 1.0, 1.0, None, 0)
        );
        assert_eq!(rng.random::<u64>(), reference.random::<u64>()); // exactly one draw was used
    }

    #[test]
    fn apply_scales_the_named_values_and_switches_drag_on() {
        let nominal = test_params();
        let p = Perturbation {
            mass: 1.1,
            inertia: 0.9,
            thrust_max: 1.05,
            time_constant: 0.8,
            drag: Some(1.5),
            ..Perturbation::nominal()
        };
        let actual = p.apply(&nominal);
        assert_eq!(actual.mass, nominal.mass * 1.1);
        assert_eq!(actual.inertia_diag_b, nominal.inertia_diag_b * 0.9);
        assert_eq!(actual.thrust_max, nominal.thrust_max * 1.05);
        assert_eq!(
            actual.motor_time_constant,
            nominal.motor_time_constant * 0.8
        );
        assert!(actual.drag_enabled);
        assert_eq!(actual.drag_linear, nominal.drag_linear * 1.5);
        // Never changed:
        assert_eq!(actual.arm_length, nominal.arm_length);
        assert_eq!(actual.yaw_torque_coeff, nominal.yaw_torque_coeff);
        assert_eq!(actual.max_rates_b, nominal.max_rates_b);
        assert_eq!(actual.rate_gain_kp, nominal.rate_gain_kp);
        assert_eq!(actual.gravity, nominal.gravity);
    }

    #[test]
    fn hover_action_commands_the_episodes_hover_thrust_through_the_nominal_mapping() {
        let nominal = test_params();
        let heavy = Perturbation {
            mass: 1.1,
            ..Perturbation::nominal()
        }
        .apply(&nominal);
        let a = hover_action(&nominal, &heavy);
        let thrust_cmd = (a[0] + 1.0) / 2.0 * 4.0 * nominal.thrust_max; // the action mapping of dynamics.rs
        assert!((thrust_cmd - heavy.mass * heavy.gravity).abs() < 1e-12);
        assert_eq!(&a[1..], &[0.0, 0.0, 0.0]);
    }

    #[test]
    fn hover_action_uses_the_nominal_thrust_scale_even_when_the_motors_are_weaker() {
        // The action mapping is the controller's belief, so a drone whose motors are really 10% weaker
        // is still commanded through the nominal scale (it does not get a bigger action to make up for it).
        let nominal = test_params();
        let weak = Perturbation {
            thrust_max: 0.9,
            ..Perturbation::nominal()
        }
        .apply(&nominal);
        let (weak_a, nominal_a) = (
            hover_action(&nominal, &weak),
            hover_action(&nominal, &nominal),
        );
        assert_eq!(weak_a, nominal_a);
    }

    #[test]
    fn noise_has_the_requested_mean_and_standard_deviation() {
        let mut rng = Pcg64Mcg::seed_from_u64(4);
        let mut values = vec![0.0_f32; 100_001]; // odd length, to cover the unpaired last value
        add_noise(&mut values, 0.05, &mut rng);
        let n = values.len() as f64;
        let mean = values.iter().map(|v| f64::from(*v)).sum::<f64>() / n;
        let var = values
            .iter()
            .map(|v| (f64::from(*v) - mean).powi(2))
            .sum::<f64>()
            / n;
        assert!(mean.abs() < 0.001, "mean {mean}");
        assert!((var.sqrt() - 0.05).abs() < 0.001, "std {}", var.sqrt());
        assert!(values.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn noise_of_zero_changes_nothing_and_draws_nothing() {
        let mut rng = Pcg64Mcg::seed_from_u64(5);
        let mut untouched = Pcg64Mcg::seed_from_u64(5);
        let mut values = [1.0_f32, 2.0, 3.0];
        add_noise(&mut values, 0.0, &mut rng);
        assert_eq!(values, [1.0, 2.0, 3.0]);
        assert_eq!(rng.random::<u64>(), untouched.random::<u64>());
    }

    #[test]
    fn a_delay_longer_than_two_policy_steps_is_refused() {
        let params = test_params(); // 10 substeps per action
        let mut ranges = Randomization::off();
        ranges.delay_max_s = 0.040;
        assert!(ranges.validate(&params, 7).is_ok());
        ranges.delay_max_s = 0.042;
        assert!(
            ranges
                .validate(&params, 7)
                .unwrap_err()
                .contains("delay_max_ms")
        );
    }

    #[test]
    fn ranges_that_could_make_a_value_zero_or_negative_are_refused() {
        let params = test_params();
        let mut ranges = Randomization::off();
        ranges.mass = 1.0;
        assert!(ranges.validate(&params, 7).unwrap_err().contains("mass"));
        let mut ranges = Randomization::off();
        ranges.gate_shift = -0.1;
        assert!(
            ranges
                .validate(&params, 7)
                .unwrap_err()
                .contains("gate_shift")
        );
    }

    #[test]
    fn shifting_gates_needs_a_track_the_fixed_arrays_can_hold() {
        let params = test_params();
        let mut ranges = Randomization::off();
        ranges.gate_shift = 0.1;
        assert!(ranges.validate(&params, MAX_SHIFTED_GATES).is_ok());
        assert!(ranges.validate(&params, MAX_SHIFTED_GATES + 1).is_err());
    }
}
