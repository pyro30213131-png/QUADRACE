//! Gates and the gate-crossing test (handoff section 8, "Gates and collisions").
//!
//! A gate is a square window in a square frame, standing in space. The drone is treated as a
//! sphere of radius `r` (`drone_radius`). Every physics substep, the segment from the drone's
//! previous position to its new one is tested against every gate's plane, in the gate's own frame:
//!
//! - **gate frame**: x along the pass direction, y left, z up (handoff section 6);
//! - `h` is half the opening (the opening is a square of side `2h`), `w` the frame width;
//! - `m = max(|y|, |z|)` at the point where the segment crosses the plane, so `m` is the distance
//!   from the gate's centre line measured in square "rings".
//!
//! ```text
//!   m <= h - r            through the opening
//!   h - r < m <= h + w + r   frame hit (the sphere touches the frame)
//!   m > h + w + r            outside the gate
//! ```
//!
//! What each case means for the episode is decided in `race.rs`; this file only classifies a
//! crossing into a `GateEvent`.
//!
//! The opening is scaled by `opening_scale` (the curriculum, handoff section 8): `h` is half of
//! `opening * opening_scale`. The frame width and the drone radius are not scaled.

use crate::math::{Mat3, Quat, Vec3};

/// One gate: where it is, which way it faces, how big its opening and frame are.
#[derive(Clone, Debug)]
pub struct Gate {
    pub center_w: Vec3, // centre of the opening, world frame, m
    /// Gate frame to world frame. Column 0 is the pass direction, column 1 is left, column 2 is up.
    pub rot_w: Mat3,
    pub opening: f64,     // m, side length of the square opening at scale 1
    pub frame_width: f64, // m, the border around the opening
}

impl Gate {
    /// `quat` is the gate's orientation, gate frame to world, scalar first `(w, x, y, z)`.
    pub fn new(center_w: Vec3, quat: Quat, opening: f64, frame_width: f64) -> Gate {
        Gate {
            center_w,
            rot_w: quat.to_rotation_matrix(),
            opening,
            frame_width,
        }
    }

    /// The gate's pass direction (its x axis) in the world frame, a unit vector.
    pub fn normal_w(&self) -> Vec3 {
        self.axis_w(0)
    }

    /// Gate-frame axis `column` (0 = pass direction, 1 = left, 2 = up) in the world frame.
    pub fn axis_w(&self, column: usize) -> Vec3 {
        let r = &self.rot_w.rows;
        Vec3::new(r[0][column], r[1][column], r[2][column])
    }

    /// A point given in the gate frame, in the world frame.
    pub fn point_to_world(&self, point_g: Vec3) -> Vec3 {
        self.center_w + self.rot_w.mul_vec(point_g)
    }

    /// A world-frame point, in the gate frame.
    pub fn point_to_gate(&self, point_w: Vec3) -> Vec3 {
        self.rot_w.transpose_mul_vec(point_w - self.center_w)
    }
}

/// Where and in which direction a movement segment crossed a gate's plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GateCrossing {
    /// `true` if the segment went the way the gate faces (from behind to in front).
    pub forward: bool,
    /// `max(|y|, |z|)` of the crossing point in the gate frame, in metres.
    pub m: f64,
}

/// What a crossing means (handoff section 8, "Outcomes").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateEvent {
    /// Nothing that matters: far from the gate, through a gate that is not the target, or through
    /// the target the wrong way.
    None,
    /// The target gate, the right way, through the opening. The target advances.
    Pass,
    /// The sphere touches the frame, in either direction, of any gate. The episode terminates.
    FrameHit,
    /// The target gate, the right way, but outside the opening and the frame, yet close enough
    /// that the drone clearly tried. The episode terminates.
    Missed,
}

/// The gates of a track, in the order they must be flown (and then around again).
#[derive(Clone, Debug)]
pub struct Track {
    pub gates: Vec<Gate>,
    /// Every gate's opening is multiplied by this (the curriculum: 2.0, 1.5, 1.0).
    pub opening_scale: f64,
    /// The drone is a sphere of this radius, m.
    pub drone_radius: f64,
    bounds_min_w: Vec3, // smallest gate-centre coordinates, for the out-of-bounds check
    bounds_max_w: Vec3,
}

impl Track {
    /// Build a track, or say what is wrong with it.
    pub fn new(gates: Vec<Gate>, opening_scale: f64, drone_radius: f64) -> Result<Track, String> {
        if gates.is_empty() {
            return Err("track_cfg: the track needs at least one gate".to_string());
        }
        if !(opening_scale.is_finite() && opening_scale > 0.0) {
            return Err(format!(
                "track_cfg: opening_scale must be greater than 0, got {opening_scale}"
            ));
        }
        if !(drone_radius.is_finite() && drone_radius >= 0.0) {
            return Err(format!(
                "track_cfg: drone_radius must be a number >= 0, got {drone_radius}"
            ));
        }
        let mut bounds_min_w = gates[0].center_w;
        let mut bounds_max_w = gates[0].center_w;
        for (i, gate) in gates.iter().enumerate() {
            if !gate.center_w.is_finite() {
                return Err(format!("track_cfg: gate {i} position must be finite"));
            }
            let rotation_ok = gate.rot_w.rows.iter().flatten().all(|v| v.is_finite());
            if !rotation_ok {
                return Err(format!(
                    "track_cfg: gate {i} orientation must be a non-zero quaternion"
                ));
            }
            if !(gate.opening.is_finite() && gate.opening > 0.0) {
                return Err(format!(
                    "track_cfg: gate {i} opening must be greater than 0, got {}",
                    gate.opening
                ));
            }
            if !(gate.frame_width.is_finite() && gate.frame_width >= 0.0) {
                return Err(format!(
                    "track_cfg: gate {i} frame_width must be a number >= 0, got {}",
                    gate.frame_width
                ));
            }
            // A drone at least as wide as the opening could never pass: refuse such a track.
            if 0.5 * gate.opening * opening_scale <= drone_radius {
                return Err(format!(
                    "track_cfg: gate {i} is too small to fly through: half its opening ({} m) \
                     must be larger than drone_radius ({drone_radius} m)",
                    0.5 * gate.opening * opening_scale
                ));
            }
            let c = gate.center_w;
            bounds_min_w = Vec3::new(
                bounds_min_w.x.min(c.x),
                bounds_min_w.y.min(c.y),
                bounds_min_w.z.min(c.z),
            );
            bounds_max_w = Vec3::new(
                bounds_max_w.x.max(c.x),
                bounds_max_w.y.max(c.y),
                bounds_max_w.z.max(c.z),
            );
        }
        Ok(Track {
            gates,
            opening_scale,
            drone_radius,
            bounds_min_w,
            bounds_max_w,
        })
    }

    pub fn len(&self) -> usize {
        self.gates.len()
    }

    pub fn is_empty(&self) -> bool {
        self.gates.is_empty()
    }

    /// Half the opening of gate `i` at the current scale: `h` in the handoff.
    pub fn half_opening(&self, i: usize) -> f64 {
        0.5 * self.gates[i].opening * self.opening_scale
    }

    /// The four corners of gate `i`'s opening in the world frame, in the handoff's order: seen
    /// while approaching, top-left, top-right, bottom-right, bottom-left. In the gate frame
    /// those are `(0, +h, +h)`, `(0, -h, +h)`, `(0, -h, -h)`, `(0, +h, -h)`.
    pub fn corners_w(&self, i: usize) -> [Vec3; 4] {
        let h = self.half_opening(i);
        let gate = &self.gates[i];
        [
            gate.point_to_world(Vec3::new(0.0, h, h)),
            gate.point_to_world(Vec3::new(0.0, -h, h)),
            gate.point_to_world(Vec3::new(0.0, -h, -h)),
            gate.point_to_world(Vec3::new(0.0, h, -h)),
        ]
    }

    /// Does the straight segment from `prev_w` to `now_w` cross the plane of gate `i`, and if so
    /// which way and where?
    ///
    /// Let `x0` and `x1` be the signed distances of the two points from the gate's plane (positive
    /// in front). A forward crossing is `x0 < 0 <= x1`, a backward one `x0 > 0 >= x1`. The
    /// half-open choice means a path that lands exactly on the plane is counted once: the next
    /// segment starts at `x = 0`, which is neither `< 0` nor `> 0`.
    pub fn crossing(&self, i: usize, prev_w: Vec3, now_w: Vec3) -> Option<GateCrossing> {
        let gate = &self.gates[i];
        let normal_w = gate.normal_w();
        let x0 = normal_w.dot(prev_w - gate.center_w);
        let x1 = normal_w.dot(now_w - gate.center_w);
        let forward = x0 < 0.0 && x1 >= 0.0;
        let backward = x0 > 0.0 && x1 <= 0.0;
        if !(forward || backward) {
            return None;
        }
        // Where along the segment the plane is (0 at `prev_w`, 1 at `now_w`), then that point
        // in the gate frame. `x0 != x1` here, because they are on different sides or x1 is 0.
        let t = x0 / (x0 - x1);
        let point_w = prev_w + (now_w - prev_w) * t;
        let point_g = gate.point_to_gate(point_w);
        Some(GateCrossing {
            forward,
            m: point_g.y.abs().max(point_g.z.abs()),
        })
    }

    /// What a crossing of gate `i` means, given whether `i` is the gate the drone must fly through
    /// next (`is_target`). See the table in the module comment and handoff section 8.
    pub fn classify(&self, i: usize, is_target: bool, crossing: GateCrossing) -> GateEvent {
        let h = self.half_opening(i);
        let w = self.gates[i].frame_width;
        let r = self.drone_radius;
        let m = crossing.m;
        if m <= h - r {
            // Through the opening: only the target, the right way, counts.
            if is_target && crossing.forward {
                GateEvent::Pass
            } else {
                GateEvent::None
            }
        } else if m <= h + w + r {
            GateEvent::FrameHit // any gate, either direction
        } else if is_target && crossing.forward && m <= 2.0 * (2.0 * h + 2.0 * w) {
            GateEvent::Missed
        } else {
            GateEvent::None
        }
    }

    /// The crossing test and its classification in one call: what happened to gate `i` while the
    /// drone moved from `prev_w` to `now_w`.
    pub fn event(&self, i: usize, is_target: bool, prev_w: Vec3, now_w: Vec3) -> GateEvent {
        match self.crossing(i, prev_w, now_w) {
            Some(crossing) => self.classify(i, is_target, crossing),
            None => GateEvent::None,
        }
    }

    /// Is `pos_w` further than `margin` outside the box that holds all gate centres, looking at
    /// x and y only? (The height limits are separate settings.)
    pub fn outside_bounds_xy(&self, pos_w: Vec3, margin: f64) -> bool {
        pos_w.x < self.bounds_min_w.x - margin
            || pos_w.x > self.bounds_max_w.x + margin
            || pos_w.y < self.bounds_min_w.y - margin
            || pos_w.y > self.bounds_max_w.y + margin
    }
}

#[cfg(test)]
pub mod test_support {
    use super::*;

    /// A gate at `center_w` that faces world +x (identity orientation), opening 1.0 m, frame 0.15 m.
    pub fn gate_facing_x(center_w: Vec3) -> Gate {
        Gate::new(center_w, Quat::IDENTITY, 1.0, 0.15)
    }

    /// Four gates around a square, a stand-in for a small track in tests. Every gate faces the
    /// next one, at height 2 m, with the nominal 1.0 m opening and 0.15 m frame.
    pub fn square_track(opening_scale: f64) -> Track {
        let half = 0.5_f64.sqrt();
        let gates = vec![
            // Pass directions: +x, +y, -x, -y (yaw 0, 90, 180, 270 degrees).
            Gate::new(Vec3::new(5.0, 0.0, 2.0), Quat::IDENTITY, 1.0, 0.15),
            Gate::new(
                Vec3::new(10.0, 5.0, 2.0),
                Quat::new(half, 0.0, 0.0, half),
                1.0,
                0.15,
            ),
            Gate::new(
                Vec3::new(5.0, 10.0, 2.0),
                Quat::new(0.0, 0.0, 0.0, 1.0),
                1.0,
                0.15,
            ),
            Gate::new(
                Vec3::new(0.0, 5.0, 2.0),
                Quat::new(half, 0.0, 0.0, -half),
                1.0,
                0.15,
            ),
        ];
        Track::new(gates, opening_scale, 0.15).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    /// A one-gate track: gate at the origin facing +x, nominal opening 1.0 (h = 0.5), frame
    /// 0.15, radius 0.15. So: pass for m <= 0.35, frame hit for 0.35 < m <= 0.80, missed gate
    /// for 0.80 < m <= 2.6 (that is 2 * (2h + 2w) = 2 * 1.3).
    fn unit_track() -> Track {
        Track::new(vec![gate_facing_x(Vec3::ZERO)], 1.0, 0.15).unwrap()
    }

    /// The event of flying straight along +x through the gate plane at `(y, z)`, as the target.
    fn fly_through_at(track: &Track, y: f64, z: f64, is_target: bool) -> GateEvent {
        track.event(0, is_target, Vec3::new(-0.01, y, z), Vec3::new(0.01, y, z))
    }

    // ----- the gate frame -----

    #[test]
    fn corners_of_a_gate_facing_x_follow_the_handoff_order() {
        let track = Track::new(vec![gate_facing_x(Vec3::new(1.0, 2.0, 3.0))], 1.0, 0.15).unwrap();
        let corners = track.corners_w(0);
        // Gate frame (0, +h, +h), (0, -h, +h), (0, -h, -h), (0, +h, -h) with h = 0.5, plus the centre.
        let want = [
            Vec3::new(1.0, 2.5, 3.5),
            Vec3::new(1.0, 1.5, 3.5),
            Vec3::new(1.0, 1.5, 2.5),
            Vec3::new(1.0, 2.5, 2.5),
        ];
        assert_eq!(corners, want);
    }

    #[test]
    fn corners_follow_the_opening_scale_but_not_the_frame_width() {
        let wide = Track::new(vec![gate_facing_x(Vec3::ZERO)], 2.0, 0.15).unwrap();
        assert!(close(wide.half_opening(0), 1.0));
        assert_eq!(wide.corners_w(0)[0], Vec3::new(0.0, 1.0, 1.0));
        assert!(close(wide.gates[0].frame_width, 0.15));
    }

    #[test]
    fn a_yawed_gate_faces_along_its_quaternion() {
        // Yaw 90 degrees: the gate's pass direction (its x axis) points along world +y, its left
        // (y axis) along world -x, and up stays up.
        let half = 0.5_f64.sqrt();
        let gate = Gate::new(Vec3::ZERO, Quat::new(half, 0.0, 0.0, half), 1.0, 0.15);
        let close_vec = |a: Vec3, b: Vec3| (a - b).norm() < 1e-9;
        assert!(close_vec(gate.normal_w(), Vec3::new(0.0, 1.0, 0.0)));
        assert!(close_vec(gate.axis_w(1), Vec3::new(-1.0, 0.0, 0.0)));
        assert!(close_vec(gate.axis_w(2), Vec3::new(0.0, 0.0, 1.0)));
    }

    #[test]
    fn a_point_converts_to_the_gate_frame_and_back() {
        let q = Quat::new(0.3, -0.5, 0.7, 0.2).normalized();
        let gate = Gate::new(Vec3::new(4.0, -2.0, 1.5), q, 1.0, 0.15);
        let p_w = Vec3::new(1.0, 2.0, 3.0);
        let round_trip = gate.point_to_world(gate.point_to_gate(p_w));
        assert!((round_trip - p_w).norm() < 1e-12);
    }

    // ----- the crossing test -----

    #[test]
    fn flying_through_the_middle_of_the_target_passes() {
        assert_eq!(
            fly_through_at(&unit_track(), 0.0, 0.0, true),
            GateEvent::Pass
        );
    }

    #[test]
    fn flying_through_a_gate_that_is_not_the_target_is_ignored() {
        assert_eq!(
            fly_through_at(&unit_track(), 0.0, 0.0, false),
            GateEvent::None
        );
    }

    #[test]
    fn flying_backwards_through_the_target_opening_is_ignored() {
        let track = unit_track();
        let event = track.event(
            0,
            true,
            Vec3::new(0.01, 0.0, 0.0),
            Vec3::new(-0.01, 0.0, 0.0),
        );
        assert_eq!(event, GateEvent::None);
    }

    #[test]
    fn the_opening_edge_is_h_minus_r_and_the_frame_edge_is_h_plus_w_plus_r() {
        let track = unit_track();
        // h - r = 0.35: just inside passes, just outside hits the frame.
        assert_eq!(fly_through_at(&track, 0.349, 0.0, true), GateEvent::Pass);
        assert_eq!(
            fly_through_at(&track, 0.351, 0.0, true),
            GateEvent::FrameHit
        );
        // h + w + r = 0.80: just inside is still the frame, just outside is a missed gate.
        assert_eq!(
            fly_through_at(&track, 0.799, 0.0, true),
            GateEvent::FrameHit
        );
        assert_eq!(fly_through_at(&track, 0.801, 0.0, true), GateEvent::Missed);
    }

    #[test]
    fn the_missed_gate_zone_ends_at_twice_the_outer_frame_width() {
        // 2 * (2h + 2w) = 2 * (1.0 + 0.3) = 2.6.
        let track = unit_track();
        assert_eq!(fly_through_at(&track, 2.599, 0.0, true), GateEvent::Missed);
        assert_eq!(fly_through_at(&track, 2.601, 0.0, true), GateEvent::None);
    }

    #[test]
    fn a_frame_hit_counts_for_any_gate_in_either_direction() {
        let track = unit_track();
        // Not the target:
        assert_eq!(fly_through_at(&track, 0.5, 0.0, false), GateEvent::FrameHit);
        // Backwards through the frame, target or not:
        for is_target in [true, false] {
            let event = track.event(
                0,
                is_target,
                Vec3::new(0.01, 0.5, 0.0),
                Vec3::new(-0.01, 0.5, 0.0),
            );
            assert_eq!(event, GateEvent::FrameHit, "is_target {is_target}");
        }
    }

    #[test]
    fn a_missed_gate_only_counts_for_the_target_going_forward() {
        let track = unit_track();
        assert_eq!(fly_through_at(&track, 1.5, 0.0, false), GateEvent::None);
        let backwards = track.event(
            0,
            true,
            Vec3::new(0.01, 1.5, 0.0),
            Vec3::new(-0.01, 1.5, 0.0),
        );
        assert_eq!(backwards, GateEvent::None);
    }

    #[test]
    fn m_is_the_larger_of_the_sideways_and_the_vertical_offset() {
        let track = unit_track();
        // 0.1 sideways but 0.4 up: m = 0.4 > 0.35, so the frame, although y alone would pass.
        assert_eq!(fly_through_at(&track, 0.1, 0.4, true), GateEvent::FrameHit);
        // The same the other way round, and the diagonal corner of the passable square.
        assert_eq!(fly_through_at(&track, 0.4, 0.1, true), GateEvent::FrameHit);
        assert_eq!(fly_through_at(&track, 0.34, 0.34, true), GateEvent::Pass);
        assert_eq!(fly_through_at(&track, -0.34, -0.34, true), GateEvent::Pass);
        assert_eq!(
            fly_through_at(&track, -0.36, 0.0, true),
            GateEvent::FrameHit
        );
    }

    #[test]
    fn the_crossing_point_is_interpolated_along_the_segment() {
        // From (-1, 0, 0) to (1, 1, 0): it reaches x = 0 half way, where y = 0.5.
        let track = unit_track();
        let hit = track
            .crossing(0, Vec3::new(-1.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 0.0))
            .unwrap();
        assert!(hit.forward);
        assert!(close(hit.m, 0.5));
        // An uneven segment: x from -0.25 to 0.75 reaches the plane a quarter of the way.
        let hit = track
            .crossing(0, Vec3::new(-0.25, 0.0, 0.0), Vec3::new(0.75, 0.0, 0.4))
            .unwrap();
        assert!(close(hit.m, 0.1));
    }

    #[test]
    fn a_segment_that_stays_on_one_side_never_crosses() {
        let track = unit_track();
        let before = track.crossing(0, Vec3::new(-2.0, 0.0, 0.0), Vec3::new(-0.5, 0.1, 0.0));
        let after = track.crossing(0, Vec3::new(0.5, 0.0, 0.0), Vec3::new(2.0, 0.1, 0.0));
        let parallel = track.crossing(0, Vec3::new(-1.0, 0.0, 0.0), Vec3::new(-1.0, 1.0, 1.0));
        assert!(before.is_none() && after.is_none() && parallel.is_none());
    }

    #[test]
    fn a_path_that_lands_exactly_on_the_plane_is_counted_once() {
        let track = unit_track();
        let first = track.crossing(0, Vec3::new(-0.1, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0));
        let second = track.crossing(0, Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.1, 0.0, 0.0));
        assert!(first.is_some_and(|c| c.forward));
        assert!(second.is_none());
        // And the same coming back.
        let back_first = track.crossing(0, Vec3::new(0.1, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0));
        let back_second = track.crossing(0, Vec3::new(0.0, 0.0, 0.0), Vec3::new(-0.1, 0.0, 0.0));
        assert!(back_first.is_some_and(|c| !c.forward));
        assert!(back_second.is_none());
    }

    #[test]
    fn a_wider_opening_widens_the_passable_zone() {
        // Scale 2: h = 1.0, pass for m <= 0.85, frame to 1.30, missed to 2 * (2 + 0.3) = 4.6.
        let track = Track::new(vec![gate_facing_x(Vec3::ZERO)], 2.0, 0.15).unwrap();
        assert_eq!(fly_through_at(&track, 0.84, 0.0, true), GateEvent::Pass);
        assert_eq!(fly_through_at(&track, 0.86, 0.0, true), GateEvent::FrameHit);
        assert_eq!(fly_through_at(&track, 1.31, 0.0, true), GateEvent::Missed);
        assert_eq!(fly_through_at(&track, 4.61, 0.0, true), GateEvent::None);
    }

    #[test]
    fn a_yawed_gate_is_crossed_along_its_own_direction() {
        // Yaw 90 degrees: the pass direction is world +y. Flying along +y through the centre passes;
        // flying along +x (sideways to the gate) never crosses its plane.
        let half = 0.5_f64.sqrt();
        let gate = Gate::new(
            Vec3::new(0.0, 5.0, 2.0),
            Quat::new(half, 0.0, 0.0, half),
            1.0,
            0.15,
        );
        let track = Track::new(vec![gate], 1.0, 0.15).unwrap();
        let through = track.event(0, true, Vec3::new(0.0, 4.9, 2.0), Vec3::new(0.0, 5.1, 2.0));
        assert_eq!(through, GateEvent::Pass);
        let sideways = track.event(0, true, Vec3::new(-1.0, 5.0, 2.0), Vec3::new(1.0, 5.0, 2.0));
        assert_eq!(sideways, GateEvent::None);
        // The gate's left (its y axis) is world -x, so an offset of 0.4 to world -x is 0.4 to the left.
        let off_centre = track.event(
            0,
            true,
            Vec3::new(-0.4, 4.9, 2.0),
            Vec3::new(-0.4, 5.1, 2.0),
        );
        assert_eq!(off_centre, GateEvent::FrameHit);
    }

    #[test]
    fn a_pitched_gate_uses_its_own_up_and_left_axes() {
        // Rotate the gate -45 degrees about world y: its pass direction tilts up to (1, 0, 1)/sqrt 2
        // and its up axis tilts back to (-1, 0, 1)/sqrt 2.
        let angle = -std::f64::consts::FRAC_PI_4;
        let q = Quat::new((0.5 * angle).cos(), 0.0, (0.5 * angle).sin(), 0.0);
        let gate = Gate::new(Vec3::new(0.0, 0.0, 3.0), q, 1.0, 0.15);
        let track = Track::new(vec![gate], 1.0, 0.15).unwrap();
        let s = 0.5_f64.sqrt();
        let up_g = Vec3::new(-s, 0.0, s); // the gate's up axis in the world frame
        let normal = Vec3::new(s, 0.0, s);
        let centre = Vec3::new(0.0, 0.0, 3.0);
        // Cross the plane 0.2 above the centre along the gate's own up axis: through the opening.
        let line = centre + up_g * 0.2;
        let passes = track.event(0, true, line - normal * 0.05, line + normal * 0.05);
        assert_eq!(passes, GateEvent::Pass);
        // 0.5 along the gate's up axis: in the frame.
        let line = centre + up_g * 0.5;
        let hits = track.event(0, true, line - normal * 0.05, line + normal * 0.05);
        assert_eq!(hits, GateEvent::FrameHit);
        // A line 0.45 m straight above the centre, flown along the gate's normal. The plane is
        // reached 0.45 * sin 45 = 0.318 m from the centre along the gate's up axis, which is inside
        // the opening (limit 0.35). A test that forgot the tilt would see 0.45 and call it a frame hit.
        let line = centre + Vec3::new(0.0, 0.0, 0.45);
        let passes = track.event(0, true, line - normal * 0.5, line + normal * 0.5);
        assert_eq!(passes, GateEvent::Pass);
    }

    // ----- building a track -----

    #[test]
    fn a_track_needs_gates_and_sensible_numbers() {
        let one = || vec![gate_facing_x(Vec3::ZERO)];
        assert!(
            Track::new(vec![], 1.0, 0.15)
                .unwrap_err()
                .contains("at least one gate")
        );
        assert!(
            Track::new(one(), 0.0, 0.15)
                .unwrap_err()
                .contains("opening_scale")
        );
        assert!(
            Track::new(one(), 1.0, -0.1)
                .unwrap_err()
                .contains("drone_radius")
        );
        let mut gate = gate_facing_x(Vec3::ZERO);
        gate.frame_width = -0.1;
        assert!(
            Track::new(vec![gate], 1.0, 0.15)
                .unwrap_err()
                .contains("frame_width")
        );
        let mut gate = gate_facing_x(Vec3::ZERO);
        gate.opening = 0.0;
        assert!(
            Track::new(vec![gate], 1.0, 0.15)
                .unwrap_err()
                .contains("opening")
        );
        let gate = gate_facing_x(Vec3::new(f64::NAN, 0.0, 0.0));
        assert!(
            Track::new(vec![gate], 1.0, 0.15)
                .unwrap_err()
                .contains("position")
        );
    }

    #[test]
    fn a_gate_no_wider_than_the_drone_is_refused() {
        // Half the opening is 0.15 at scale 0.3: no room for a drone of radius 0.15.
        let err = Track::new(vec![gate_facing_x(Vec3::ZERO)], 0.3, 0.15).unwrap_err();
        assert!(err.contains("too small"), "{err}");
    }

    #[test]
    fn a_zero_quaternion_is_refused() {
        let gate = Gate::new(Vec3::ZERO, Quat::new(0.0, 0.0, 0.0, 0.0), 1.0, 0.15);
        assert!(
            Track::new(vec![gate], 1.0, 0.15)
                .unwrap_err()
                .contains("quaternion")
        );
    }

    #[test]
    fn the_bounding_box_check_looks_at_x_and_y_of_the_gate_centres() {
        let track = square_track(1.0); // centres span x in [0, 10], y in [0, 10]
        assert!(!track.outside_bounds_xy(Vec3::new(-4.9, 5.0, 2.0), 5.0));
        assert!(track.outside_bounds_xy(Vec3::new(-5.1, 5.0, 2.0), 5.0));
        assert!(track.outside_bounds_xy(Vec3::new(15.1, 5.0, 2.0), 5.0));
        assert!(!track.outside_bounds_xy(Vec3::new(5.0, 14.9, 2.0), 5.0));
        assert!(track.outside_bounds_xy(Vec3::new(5.0, 15.1, 2.0), 5.0));
        assert!(track.outside_bounds_xy(Vec3::new(5.0, -5.1, 2.0), 5.0));
        // Height is not part of this check.
        assert!(!track.outside_bounds_xy(Vec3::new(5.0, 5.0, 100.0), 5.0));
    }
}
