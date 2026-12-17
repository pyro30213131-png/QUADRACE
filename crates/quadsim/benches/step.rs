//! Simulator throughput benchmark (milestone 2). Run it with `cargo bench -p quadsim`.
//!
//! One "env step" is one 50 Hz policy step of one drone: 10 physics substeps, each with the rate
//! controller, allocation, motor lag and an RK4 step. The numbers criterion prints as
//! `thrpt` ("elements per second") are env steps per second.
//!
//! This measures the Rust simulator only, with no Python in the loop. The first two groups time
//! physics alone; `race_task_step` (milestone 4) times the whole racing task on top of it.
//!
//! The drone constants below are a copy of `configs/drone.yaml` (the Rust code has no YAML
//! reader; the Python layer reads the file). They only set how much work is timed, and the work
//! does not depend on their exact values.

use _quadsim::batch::{Batch, StepBuffers};
use _quadsim::env::Task;
use _quadsim::math::{Quat, Vec3};
use _quadsim::params::DroneParams;
use _quadsim::race::{RaceConfig, StartMode};
use _quadsim::randomize::Randomization;
use _quadsim::track::{Gate, Track};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use std::f64::consts::PI;
use std::hint::black_box;
use std::time::Duration;

fn bench_params() -> DroneParams {
    DroneParams {
        mass: 0.75,
        inertia_diag_b: Vec3::new(0.0025, 0.0021, 0.0043),
        arm_length: 0.15,
        thrust_min: 0.0,
        thrust_max: 8.5,
        motor_time_constant: 0.03,
        yaw_torque_coeff: 0.02,
        max_rates_b: Vec3::new(10.0, 10.0, 4.0),
        rate_gain_kp: Vec3::new(20.0, 20.0, 10.0),
        drag_enabled: false,
        drag_linear: Vec3::new(0.3, 0.3, 0.3),
        gravity: 9.81,
        physics_hz: 500.0,
        policy_hz: 50.0,
    }
}

/// 64 different action sets for `n` drones: near hover with small wiggles, so the drones keep
/// flying about instead of all doing the same thing. Cycled through, one per iteration.
fn action_sets(n: usize) -> Vec<Vec<f32>> {
    (0..64)
        .map(|set| {
            (0..n * 4)
                .map(|k| {
                    let wiggle = ((set * 13 + k) as f32 * 0.37).sin() * 0.3;
                    if k % 4 == 0 {
                        -0.57 + wiggle * 0.3
                    } else {
                        wiggle
                    }
                })
                .collect()
        })
        .collect()
}

/// One drone, on the calling thread: the cost of a single env step with no threading at all.
fn single_env(c: &mut Criterion) {
    let mut batch = Batch::new(1, bench_params(), Some(1)).unwrap();
    let actions = action_sets(1);
    let mut i = 0;
    let mut group = c.benchmark_group("single_env");
    group.throughput(Throughput::Elements(1));
    group.bench_function("step_sequential", |b| {
        b.iter(|| {
            batch.step_sequential(black_box(&actions[i % 64])).unwrap();
            i += 1;
        })
    });
    group.finish();
}

/// Many drones, on the calling thread, then spread over 2, 4, 8 and 16 threads.
fn batched(c: &mut Criterion) {
    let mut group = c.benchmark_group("batch_step");
    group.sample_size(20);
    group.measurement_time(Duration::from_secs(3));
    for n in [1024_usize, 4096, 16384] {
        let actions = action_sets(n);
        group.throughput(Throughput::Elements(n as u64));

        let mut sequential = Batch::new(n, bench_params(), Some(1)).unwrap();
        let mut i = 0;
        group.bench_function(BenchmarkId::new("sequential", n), |b| {
            b.iter(|| {
                sequential
                    .step_sequential(black_box(&actions[i % 64]))
                    .unwrap();
                i += 1;
            })
        });

        for threads in [2_usize, 4, 8, 16] {
            let mut batch = Batch::new(n, bench_params(), Some(threads)).unwrap();
            let mut i = 0;
            group.bench_function(BenchmarkId::new(format!("{threads}_threads"), n), |b| {
                b.iter(|| {
                    batch.step(black_box(&actions[i % 64])).unwrap();
                    i += 1;
                })
            });
        }
    }
    group.finish();
}

/// The figure-8 track of `configs/track_fig8.yaml` (milestone 4), built from the handoff's formula:
/// eight gates at 2 m height on `x = 8 sin s, y = 4 sin 2 s`, each facing along the curve's tangent.
/// A copy, like `bench_params`: it only sets how much work is timed.
fn bench_race_config() -> RaceConfig {
    let gates = (0..8)
        .map(|k| {
            let s = PI / 8.0 + k as f64 * PI / 4.0;
            let position = Vec3::new(8.0 * s.sin(), 4.0 * (2.0 * s).sin(), 2.0);
            let yaw = (8.0 * (2.0 * s).cos()).atan2(8.0 * s.cos());
            let orientation = Quat::new((0.5 * yaw).cos(), 0.0, 0.0, (0.5 * yaw).sin());
            Gate::new(position, orientation, 1.0, 0.15)
        })
        .collect();
    RaceConfig {
        track: Track::new(gates, 2.0, 0.15).unwrap(),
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

/// The racing task: the same drones, plus the gate-crossing test after every substep, the 43-value
/// observation, the reward and the episode ends with their random resets. Drones that crash restart
/// at once, so the time for resets is included. 1, 2, 4, 8, then 16 threads.
fn race_task(c: &mut Criterion) {
    let mut group = c.benchmark_group("race_task_step");
    group.sample_size(20);
    group.measurement_time(Duration::from_secs(3));
    let n = 2048_usize;
    let actions = action_sets(n);
    group.throughput(Throughput::Elements(n as u64));
    for threads in [1_usize, 2, 4, 8, 16] {
        let task = Task::Race(Box::new(bench_race_config()));
        let mut batch = Batch::with_task(n, bench_params(), task, 1, Some(threads)).unwrap();
        let obs_dim = batch.obs_dim().unwrap();
        let mut first_obs = vec![0.0_f32; n * obs_dim];
        batch.reset_task(Some(1), &mut first_obs).unwrap();
        let mut obs = vec![0.0_f32; n * obs_dim];
        let mut final_obs = vec![0.0_f32; n * obs_dim];
        let mut reward_terms = vec![0.0_f32; n * 5];
        let mut reward = vec![0.0_f32; n];
        let mut terminated = vec![false; n];
        let mut truncated = vec![false; n];
        let mut cause = vec![0_u8; n];
        let mut gates_passed = vec![0_u8; n];
        let mut gate_index = vec![0_u8; n];
        let mut i = 0;
        group.bench_function(BenchmarkId::new(format!("{threads}_threads"), n), |b| {
            b.iter(|| {
                let mut out = StepBuffers {
                    obs: &mut obs,
                    reward: &mut reward,
                    terminated: &mut terminated,
                    truncated: &mut truncated,
                    final_obs: &mut final_obs,
                    reward_terms: &mut reward_terms,
                    cause: &mut cause,
                    gates_passed: &mut gates_passed,
                    gate_index: &mut gate_index,
                };
                batch
                    .step_task(black_box(&actions[i % 64]), &mut out)
                    .unwrap();
                i += 1;
            })
        });
    }
    group.finish();
}

criterion_group!(benches, single_env, batched, race_task);
criterion_main!(benches);
