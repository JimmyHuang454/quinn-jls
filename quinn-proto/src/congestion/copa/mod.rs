//! Copa: practical delay-based congestion control
//!
//! Arun and Balakrishnan, "Copa: Practical Delay-Based Congestion Control for the Internet",
//! NSDI 2018. For online adaptive `delta` selection (`copa-auto-v3`), see
//! [`crate::congestion::CopaAutoV3`].
//!
//! Control law: the queueing delay is `d_q = RTT_standing - RTT_min`, where `RTT_min` is the
//! minimum RTT over 10 s and `RTT_standing` the minimum over the last half smoothed RTT. The
//! target rate is `1 / (delta * d_q)` packets per second and the current rate
//! `cwnd / RTT_standing`. On every acknowledged packet the window moves towards the target by
//! `v / (delta * cwnd)` packets, where the velocity `v` doubles every RTT once the window has
//! moved in the same direction for three RTTs. Packets are paced at `2 * cwnd / RTT_standing`.
//! At equilibrium `lambda * d_q = 1 / delta`.
//!
//! The competitive mode (enabled by default, see [`CopaConfig::mode_switching`]) handles
//! buffer-filling competitors: when the queue has not been nearly empty for five RTTs, `1/delta`
//! grows by one packet per RTT and is halved on loss. Naming in the delta trade-off paper:
//! `Copa` / `Copa-NC` use a fixed delta with the competitive mode on / off.

use std::any::Any;
use std::sync::Arc;

use super::{BASE_DATAGRAM_SIZE, Controller, ControllerFactory, ControllerMetrics};
use crate::connection::RttEstimator;
use crate::packet::SpaceId;
use crate::{Duration, Instant};

mod filter;
#[cfg(test)]
mod scenarios;
#[cfg(test)]
mod sim;
#[cfg(test)]
mod tests;

use filter::{Kind, WindowedFilter};

/// Minimum congestion window in packets (as in the ns-3 implementation)
const MIN_WINDOW_PACKETS: u64 = 4;

/// Upper bound of the window, to keep the floating-point arithmetic sane
const MAX_WINDOW: f64 = (1u64 << 40) as f64;

/// Direction in which the window moved during the last RTT
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Direction {
    None,
    Up,
    Down,
}

/// How the velocity parameter is updated
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopaVelocity {
    /// Rule of the paper: once per window, compare cwnd with its value one window earlier;
    /// reset to 1 when the direction changes, double each window after three in the same
    /// direction
    Paper,
    /// Rule of the authors' genericCC implementation: count the increase/decrease decisions of
    /// the ACKs of each RTT, double while the majority keeps the direction, reset otherwise
    GenericCc,
}

/// Pure NSDI'18 fixed-delta Copa congestion controller
#[derive(Debug, Clone)]
pub struct Copa {
    config: Arc<CopaConfig>,
    current_mtu: u64,
    /// Congestion window in bytes, fractional so that small steps on large windows add up
    window: f64,
    slow_start: bool,

    rtt_min: WindowedFilter,
    rtt_standing: WindowedFilter,
    rtt_max: WindowedFilter,
    srtt: Duration,
    standing: Option<Duration>,
    dq: Duration,

    delta: f64,
    competitive: bool,
    last_nearly_empty: Instant,
    last_delta_decrease: Option<Instant>,
    delta_before_decrease: Option<f64>,

    velocity: u64,
    direction: Direction,
    same_direction: u32,
    last_recorded_window: Option<(Instant, f64)>,
    ack_votes: i64,
    prev_vote_dir: i64,
}

impl Copa {
    /// Construct a state using the given `config` and current time `now`
    pub fn new(config: Arc<CopaConfig>, now: Instant, current_mtu: u16) -> Self {
        Self {
            current_mtu: u64::from(current_mtu),
            window: config.initial_window as f64,
            slow_start: true,
            rtt_min: WindowedFilter::new(Kind::Min),
            rtt_standing: WindowedFilter::new(Kind::Min),
            rtt_max: WindowedFilter::new(Kind::Max),
            srtt: Duration::ZERO,
            standing: None,
            dq: Duration::ZERO,
            delta: config.delta,
            competitive: false,
            last_nearly_empty: now,
            last_delta_decrease: None,
            delta_before_decrease: None,
            velocity: 1,
            direction: Direction::None,
            same_direction: 0,
            last_recorded_window: None,
            ack_votes: 0,
            prev_vote_dir: 1,
            config,
        }
    }

    /// Delta currently used by the control law
    pub fn delta(&self) -> f64 {
        self.delta
    }

    /// Current velocity parameter
    pub fn velocity(&self) -> u64 {
        self.velocity
    }

    /// Whether the competitive mode is active
    pub fn is_competitive(&self) -> bool {
        self.competitive
    }

    /// Whether the controller is still in its initial slow start
    pub fn in_slow_start(&self) -> bool {
        self.slow_start
    }

    /// Last measured queueing delay `RTT_standing - RTT_min`
    pub fn queueing_delay(&self) -> Duration {
        self.dq
    }

    /// Minimum RTT over the configured window, `None` before the first sample
    pub fn min_rtt(&self) -> Option<Duration> {
        self.rtt_min.get()
    }

    /// Minimum RTT over the last half smoothed RTT, `None` before the first sample
    pub fn standing_rtt(&self) -> Option<Duration> {
        self.standing
    }

    fn minimum_window(&self) -> f64 {
        (MIN_WINDOW_PACKETS * self.current_mtu) as f64
    }

    fn window_packets(&self) -> f64 {
        (self.window / self.current_mtu as f64).max(1.0)
    }

    /// Switch between the default and the competitive mode
    fn update_mode(&mut self, now: Instant, dq: Duration, rtt_min: Duration) {
        if !self.config.mode_switching {
            return;
        }
        let rtt_max = self.rtt_max.get().unwrap_or(rtt_min);
        let dq_s = dq.as_secs_f64();
        let span_s = rtt_max.saturating_sub(rtt_min).as_secs_f64();
        // "Nearly empty": queueing delay below 10% of the RTT oscillation of the last four RTTs
        let nearly_empty = dq.is_zero() || dq_s < 0.1 * span_s;
        if nearly_empty {
            self.last_nearly_empty = now;
        }
        let competitive = now.saturating_duration_since(self.last_nearly_empty) > 5 * self.srtt;
        if competitive != self.competitive {
            self.competitive = competitive;
            self.delta = self.config.delta;
            self.last_delta_decrease = None;
            self.delta_before_decrease = None;
            tracing::debug!(competitive, "copa mode switch");
        }
    }

    /// Velocity rule of the paper, evaluated once per window
    fn update_velocity_paper(&mut self, now: Instant) {
        let Some((recorded_at, recorded_window)) = self.last_recorded_window else {
            self.last_recorded_window = Some((now, self.window));
            return;
        };
        if now.saturating_duration_since(recorded_at) < self.srtt {
            return;
        }
        let direction = if self.window > recorded_window {
            Direction::Up
        } else {
            Direction::Down
        };
        if direction != self.direction {
            self.velocity = 1;
            self.same_direction = 0;
        } else {
            self.same_direction += 1;
            if self.same_direction >= 3 {
                self.velocity = self.velocity.saturating_mul(2);
            }
        }
        self.cap_velocity();
        self.direction = direction;
        self.last_recorded_window = Some((now, self.window));
    }

    /// Velocity rule of genericCC: votes of the ACKs during the last RTT
    fn update_velocity_generic_cc(&mut self, now: Instant, increase: bool, rtt: Duration) {
        let recorded_at = self.last_recorded_window.map_or(now, |(t, _)| t);
        if self.last_recorded_window.is_none() {
            self.last_recorded_window = Some((now, self.window));
        }
        if recorded_at + rtt < now {
            if self.prev_vote_dir * self.ack_votes > 0 {
                self.velocity = self.velocity.saturating_mul(2);
            } else {
                self.velocity = 1;
                self.prev_vote_dir = -self.prev_vote_dir;
            }
            self.last_recorded_window = Some((now, self.window));
            self.ack_votes = 0;
        }
        if self.velocity as f64 > self.delta * self.window_packets() {
            self.velocity /= 2;
        }
        self.velocity = self.velocity.max(1);
        self.ack_votes += if increase { 1 } else { -1 };
        self.direction = if increase {
            Direction::Up
        } else {
            Direction::Down
        };
    }

    /// As in genericCC, a step of `v / (delta * cwnd)` must not exceed one packet per ACK
    fn cap_velocity(&mut self) {
        let limit = self.delta * self.window_packets();
        while self.velocity > 1 && self.velocity as f64 > limit {
            self.velocity /= 2;
        }
    }

    fn reset_velocity(&mut self) {
        self.velocity = 1;
        self.direction = Direction::None;
        self.same_direction = 0;
        self.last_recorded_window = None;
        self.ack_votes = 0;
        self.prev_vote_dir = 1;
    }

    /// Sending rate in bytes per second Copa wants packets paced at
    ///
    /// Reported to the connection as [`ControllerMetrics::pacing_rate`], which drives the pacer.
    pub(super) fn pacing_rate(&self) -> Option<u64> {
        // Twice cwnd / RTT_standing, to accommodate pacing imperfections (section 2.1)
        let standing = self.standing?.as_secs_f64();
        if standing <= 0.0 {
            return None;
        }
        Some((2.0 * self.window / standing) as u64)
    }
}

impl Controller for Copa {
    fn on_ack(
        &mut self,
        now: Instant,
        sent: Instant,
        bytes: u64,
        _pn: u64,
        _space: SpaceId,
        app_limited: bool,
        rtt: &RttEstimator,
    ) {
        let sample = now.saturating_duration_since(sent);
        // The connection updates its RTT estimator after the congestion controller has seen the
        // acknowledged packets, so the very first samples fall back to the initial RTT
        self.srtt = rtt.get();
        let srtt = self.srtt;

        self.rtt_min.update(
            now,
            sample,
            self.config.min_rtt_window.max(Duration::from_micros(1)),
        );
        self.rtt_standing
            .update(now, sample, (srtt / 2).max(Duration::from_micros(1)));
        self.rtt_max
            .update(now, sample, (4 * srtt).max(Duration::from_micros(1)));
        let (Some(rtt_min), Some(standing)) = (self.rtt_min.get(), self.rtt_standing.get()) else {
            return;
        };
        if standing.is_zero() {
            return;
        }
        self.standing = Some(standing);
        // eq. (2) of the paper
        let dq = standing.saturating_sub(rtt_min);
        self.dq = dq;

        self.update_mode(now, dq, rtt_min);

        let mss = self.current_mtu as f64;
        let acked_packets = bytes as f64 / mss;
        if !self.competitive {
            self.delta = self.config.delta;
        } else {
            // Additive increase of 1/delta: one packet per RTT
            self.delta = 1.0 / (1.0 / self.delta + acked_packets / self.window_packets());
        }

        let increase = if dq.is_zero() {
            true
        } else {
            // Target rate 1 / (delta dq) against the current rate cwnd / RTT_standing, both in
            // packets per second.
            let target = 1.0 / (self.delta * dq.as_secs_f64());
            let current = self.window / mss / standing.as_secs_f64();
            target >= current
        };

        if app_limited && increase {
            // The window was not the limit: growing it would not be backed by any measurement
            return;
        }

        if !(increase && self.slow_start) {
            match self.config.velocity {
                CopaVelocity::Paper => self.update_velocity_paper(now),
                CopaVelocity::GenericCc => self.update_velocity_generic_cc(now, increase, sample),
            }
        }

        if increase {
            if self.slow_start {
                // One packet per acknowledged packet: cwnd doubles per RTT, clocked by the ACKs
                self.window += bytes as f64;
            } else {
                self.window += acked_packets * mss * self.velocity as f64
                    / (self.delta * self.window_packets());
            }
        } else {
            self.slow_start = false;
            let step =
                acked_packets * mss * self.velocity as f64 / (self.delta * self.window_packets());
            self.window -= step;
        }
        self.window = self.window.clamp(self.minimum_window(), MAX_WINDOW);
    }

    fn on_congestion_event(
        &mut self,
        now: Instant,
        _sent: Instant,
        is_persistent_congestion: bool,
        _is_ecn: bool,
        _lost_bytes: u64,
        _largest_lost: u64,
        _space: SpaceId,
    ) {
        if is_persistent_congestion {
            // Comparable to a TCP retransmission timeout, which the paper does not cover: as TCP
            // does (RFC 5681), restart from the minimum window in slow start
            self.window = self.minimum_window();
            self.slow_start = true;
            self.reset_velocity();
            return;
        }
        // The default mode ignores loss, which makes Copa robust to non-congestive losses. The
        // competitive mode halves 1/delta at most once per RTT, like NewReno halves its window.
        if !self.competitive {
            return;
        }
        if self
            .last_delta_decrease
            .is_some_and(|last| now.saturating_duration_since(last) < self.srtt)
        {
            return;
        }
        self.delta_before_decrease = Some(self.delta);
        self.delta = self.config.delta.min(2.0 * self.delta);
        self.last_delta_decrease = Some(now);
    }

    fn on_spurious_congestion_event(&mut self) {
        if let (true, Some(delta)) = (self.competitive, self.delta_before_decrease.take()) {
            self.delta = delta;
        }
    }

    fn on_mtu_update(&mut self, new_mtu: u16) {
        self.current_mtu = u64::from(new_mtu);
        self.window = self.window.max(self.minimum_window());
    }

    fn window(&self) -> u64 {
        self.window as u64
    }

    fn metrics(&self) -> ControllerMetrics {
        ControllerMetrics {
            congestion_window: self.window(),
            ssthresh: None,
            pacing_rate: self.pacing_rate(),
            bandwidth_estimate: None,
            send_quantum: None,
        }
    }

    fn clone_box(&self) -> Box<dyn Controller> {
        Box::new(self.clone())
    }

    fn initial_window(&self) -> u64 {
        self.config.initial_window
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any> {
        self
    }
}

/// Configuration for the [`Copa`] congestion controller
///
/// The defaults are those of the NSDI'18 paper (delta 0.5, competitive mode on).
#[derive(Debug, Clone)]
pub struct CopaConfig {
    initial_window: u64,
    delta: f64,
    mode_switching: bool,
    min_rtt_window: Duration,
    velocity: CopaVelocity,
}

impl CopaConfig {
    /// Copa with the competitive mode off (Copa-NC)
    pub fn copa_nc() -> Self {
        let mut config = Self::default();
        config.mode_switching(false);
        config
    }

    /// Default limit on the amount of outstanding data in bytes
    pub fn initial_window(&mut self, value: u64) -> &mut Self {
        self.initial_window = value;
        self
    }

    /// Latency factor delta of the default mode (0.5 in the paper)
    ///
    /// Smaller values tolerate more queueing for more throughput. Panics unless positive and
    /// finite.
    pub fn delta(&mut self, value: f64) -> &mut Self {
        assert!(value > 0.0 && value.is_finite(), "delta must be positive");
        self.delta = value;
        self
    }

    /// Whether Copa switches to the competitive mode when a buffer-filling flow keeps the queue
    /// from draining (on by default, as in the paper)
    pub fn mode_switching(&mut self, value: bool) -> &mut Self {
        self.mode_switching = value;
        self
    }

    /// Window of the minimum RTT filter (10 s in the paper)
    pub fn min_rtt_window(&mut self, value: Duration) -> &mut Self {
        self.min_rtt_window = value;
        self
    }

    /// Velocity update rule
    pub fn velocity(&mut self, value: CopaVelocity) -> &mut Self {
        self.velocity = value;
        self
    }
}

impl Default for CopaConfig {
    fn default() -> Self {
        Self {
            initial_window: 14720.clamp(2 * BASE_DATAGRAM_SIZE, 10 * BASE_DATAGRAM_SIZE),
            delta: 0.5,
            mode_switching: true,
            min_rtt_window: Duration::from_secs(10),
            velocity: CopaVelocity::Paper,
        }
    }
}

impl ControllerFactory for CopaConfig {
    fn build(self: Arc<Self>, now: Instant, current_mtu: u16) -> Box<dyn Controller> {
        Box::new(Copa::new(self, now, current_mtu))
    }
}
