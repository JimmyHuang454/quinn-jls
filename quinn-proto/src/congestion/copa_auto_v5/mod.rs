//! Copa-Auto v5: single-loop direct-delay congestion control with triangle-gated L2 `CV^2`
//! fading estimation and lightweight `PROBE_RTT`.
//!
//! Ported 1:1 from `copa_auto_v5.h` in `copa-delta-repro`:
//! - Single-loop physical AIMD on `cwnd` directly targeting
//!   `d_target(W) = j + w_opt + max(2 * pkt_us, j / 4, alpha(R0) / sqrt(W))`,
//!   eliminating the `delta` outer loop, OLS/Richardson spectral buffers, and two-stage
//!   `PROBE_EMPTY` state machine.
//! - Zero-array 2-bin triangle-gated L2 squared coefficient of variation (`CV^2`) estimator
//!   driving closed-form optimal queue margin `w_opt` (`k = (dt / 2) * CV^2_hat`).
//! - Passive low-flight `(R0, j)` observer plus unified lightweight `PROBE_RTT` for loaded flows.
//! - Default mode is 100% loss-insensitive (only persistent congestion resets), with optional
//!   delay-triggered competitive mode (`copa-auto-v5` vs `copa-auto-v5-nc`).

use std::any::Any;
use std::sync::Arc;

use super::{BASE_DATAGRAM_SIZE, Controller, ControllerFactory, ControllerMetrics};
use crate::connection::RttEstimator;
use crate::packet::SpaceId;
use crate::{Duration, Instant};

mod core;
mod math;
mod rate_sampler;
#[cfg(test)]
mod tests;

pub use self::core::CopaAutoV5Phase;
use self::core::{COPA_V5_MIN_CWND_PKTS, CopaV5Cfg, CopaV5State};
use self::rate_sampler::RateSampler;

/// Online physical estimates and controller state exposed by [`CopaAutoV5::estimate`]
#[derive(Debug, Clone, Copy)]
pub struct CopaAutoV5Estimate {
    /// Current base RTT `R0` in microseconds (`0` before the first sample)
    pub base_rtt_us: u64,
    /// Estimated non-queue jitter floor `j` in microseconds (`None` until calibrated or fixed)
    pub jitter_us: Option<u64>,
    /// Estimated Kingman burst-to-capacity ratio `k = (dt / 2) * CV^2_hat` in microseconds
    pub k_us: u64,
    /// Closed-form optimal queue margin `w_opt` in microseconds
    pub w_opt_us: u64,
    /// Active single-loop target queueing delay `d_target(W)` in microseconds
    pub dq_target_us: u64,
    /// Active phase of the `copa-auto-v5` state machine
    pub phase: CopaAutoV5Phase,
    /// Whether delay-only competitive mode is currently active
    pub competitive: bool,
}

/// Configuration for [`CopaAutoV5`]
#[derive(Debug, Clone)]
pub struct CopaAutoV5Config {
    initial_window: u64,
    mode_switching: bool,
    jitter_us: i32,
    theta_milli: u32,
}

impl CopaAutoV5Config {
    /// `copa-auto-v5` with competitive mode off (`copa-auto-v5-nc`)
    pub fn copa_auto_v5_nc() -> Self {
        let mut cfg = Self::default();
        cfg.mode_switching(false);
        cfg
    }

    /// Initial congestion window in bytes
    pub fn initial_window(&mut self, value: u64) -> &mut Self {
        self.initial_window = value;
        self
    }

    /// Enable or disable delay-triggered competitive mode (`true` by default)
    pub fn mode_switching(&mut self, value: bool) -> &mut Self {
        self.mode_switching = value;
        self
    }

    /// Fixed jitter floor in microseconds (`< 0` probes online via `PROBE_RTT`; `>= 0` fixes `j`)
    pub fn jitter_us(&mut self, value: i32) -> &mut Self {
        self.jitter_us = value;
        self
    }

    /// Fixed jitter floor in milliseconds (`< 0` probes online; `>= 0` fixes `j`)
    pub fn jitter_floor_ms(&mut self, value: f64) -> &mut Self {
        assert!(value.is_finite(), "jitter_floor_ms must be finite");
        self.jitter_us = if value < 0.0 {
            -1
        } else {
            (value * 1000.0).round().clamp(0.0, 100_000.0) as i32
        };
        self
    }

    /// Preference `theta` between throughput and delay, within `[0.01, 0.995]` (`0.5` by default)
    ///
    /// Maximizes `theta * ln(rho) - (1 - theta) * ln(D)`: `0.5` is power-optimal, lower values
    /// favor delay, and higher values favor throughput.
    pub fn tradeoff(&mut self, theta: f64) -> &mut Self {
        assert!(
            (0.01..=0.995).contains(&theta),
            "tradeoff must be within [0.01, 0.995]"
        );
        self.theta_milli = (theta * 1000.0).round().clamp(10.0, 995.0) as u32;
        self
    }
}

impl Default for CopaAutoV5Config {
    fn default() -> Self {
        Self {
            initial_window: 14720.clamp(2 * BASE_DATAGRAM_SIZE, 10 * BASE_DATAGRAM_SIZE),
            mode_switching: true,
            jitter_us: -1,
            theta_milli: 500,
        }
    }
}

impl ControllerFactory for CopaAutoV5Config {
    fn build(self: Arc<Self>, now: Instant, current_mtu: u16) -> Box<dyn Controller> {
        Box::new(CopaAutoV5::new(self, now, current_mtu))
    }
}

/// Copa-Auto v5 congestion controller
#[derive(Debug, Clone)]
pub struct CopaAutoV5 {
    config: Arc<CopaAutoV5Config>,
    epoch: Instant,
    current_mtu: u64,
    state: CopaV5State,
    rate_sampler: RateSampler,
    has_packet_sent: bool,
    batch_acked_bytes: u64,
    batch_largest_pn: Option<u64>,
    batch_latest_rtt: Option<Duration>,
    batch_srtt: Duration,
    batch_app_limited: bool,
}

impl CopaAutoV5 {
    /// Construct a [`CopaAutoV5`] controller using `config`, current time `now`, and `current_mtu`
    pub fn new(config: Arc<CopaAutoV5Config>, now: Instant, current_mtu: u16) -> Self {
        let mtu = u64::from(current_mtu).max(536);
        let init_pkts = ((config.initial_window / mtu) as u32).max(10);
        let cfg = CopaV5Cfg {
            mode_switching: config.mode_switching,
            jitter_us: config.jitter_us,
            theta_milli: config.theta_milli,
        };
        // Start timestamps at 1 us so 0 always serves unambiguously as the unset sentinel in core
        Self {
            config,
            epoch: now,
            current_mtu: u64::from(current_mtu),
            state: CopaV5State::new(cfg, 1, init_pkts),
            rate_sampler: RateSampler::default(),
            has_packet_sent: false,
            batch_acked_bytes: 0,
            batch_largest_pn: None,
            batch_latest_rtt: None,
            batch_srtt: Duration::ZERO,
            batch_app_limited: false,
        }
    }

    /// Snapshot of current online physical estimates and controller state
    pub fn estimate(&self) -> CopaAutoV5Estimate {
        CopaAutoV5Estimate {
            base_rtt_us: self.state.base_rtt_us,
            jitter_us: self.state.has_jitter.then_some(self.state.jitter_us),
            k_us: self.state.k_us,
            w_opt_us: self.state.w_opt_us,
            dq_target_us: self.state.dq_target_us,
            phase: self.state.phase(),
            competitive: self.state.competitive,
        }
    }

    /// Current queueing delay `d_q = standing_rtt - base_rtt`
    pub fn queueing_delay(&self) -> Duration {
        Duration::from_micros(self.state.dq_us)
    }

    /// Active single-loop target queueing delay `d_target(W)`
    pub fn target_queueing_delay(&self) -> Duration {
        Duration::from_micros(self.state.dq_target_us)
    }

    /// Current base RTT estimate `R0`, `None` before the first ACK
    pub fn min_rtt(&self) -> Option<Duration> {
        (self.state.base_rtt_us > 0).then(|| Duration::from_micros(self.state.base_rtt_us))
    }

    /// Whether delay-only competitive mode is currently active
    pub fn is_competitive(&self) -> bool {
        self.state.competitive
    }

    /// Whether the controller is still in initial slow start
    pub fn in_slow_start(&self) -> bool {
        self.state.slow_start
    }

    /// Current velocity parameter
    pub fn velocity(&self) -> u32 {
        self.state.velocity
    }

    #[inline]
    fn now_us(&self, now: Instant) -> u64 {
        (now.saturating_duration_since(self.epoch).as_micros() as u64).saturating_add(1)
    }

    #[inline]
    fn mss(&self) -> u32 {
        (self.current_mtu as u32).max(536)
    }
}

impl Controller for CopaAutoV5 {
    fn on_sent(&mut self, now: Instant, bytes: u64, last_packet_number: u64) {
        if !self.has_packet_sent {
            self.rate_sampler
                .on_packet_sent(now, last_packet_number, bytes);
        }
    }

    fn on_packet_sent(&mut self, now: Instant, bytes: u16, packet_number: u64, space: SpaceId) {
        if space != SpaceId::Data {
            return;
        }
        self.has_packet_sent = true;
        self.rate_sampler
            .on_packet_sent(now, packet_number, u64::from(bytes));
    }

    fn on_app_limited(&mut self, in_flight: u64) {
        self.rate_sampler.on_app_limited(in_flight);
    }

    fn on_ack(
        &mut self,
        now: Instant,
        sent: Instant,
        bytes: u64,
        pn: u64,
        space: SpaceId,
        app_limited: bool,
        rtt: &RttEstimator,
    ) {
        if space != SpaceId::Data {
            return;
        }
        self.rate_sampler.on_packet_acked(now, pn, bytes);
        self.batch_acked_bytes = self.batch_acked_bytes.saturating_add(bytes);
        self.batch_srtt = rtt.get();
        self.batch_app_limited |= app_limited;
        if self.batch_largest_pn.is_none_or(|prev| pn >= prev) {
            self.batch_largest_pn = Some(pn);
            self.batch_latest_rtt = Some(now.saturating_duration_since(sent));
        }
    }

    fn on_end_acks(
        &mut self,
        now: Instant,
        in_flight: u64,
        app_limited: bool,
        largest_packet_num_acked: Option<u64>,
        space: SpaceId,
    ) {
        if space != SpaceId::Data || self.batch_acked_bytes == 0 {
            return;
        }
        let acked_bytes = self.batch_acked_bytes;
        let latest_rtt = self.batch_latest_rtt.take().unwrap_or(Duration::ZERO);
        let srtt = self.batch_srtt;
        let batch_app_limited = self.batch_app_limited;
        self.batch_acked_bytes = 0;
        self.batch_largest_pn = None;
        self.batch_app_limited = false;

        let rs = self.rate_sampler.finish_ack_batch(
            now,
            app_limited || batch_app_limited,
            largest_packet_num_acked,
        );

        let now_us = self.now_us(now);
        let rtt_sample_us = if latest_rtt.is_zero() {
            0
        } else {
            (latest_rtt.as_micros() as u64).max(1)
        };
        let srtt_us = srtt.as_micros() as u64;
        let mss = self.mss();
        let acked_pkts = ((acked_bytes / u64::from(mss)).max(1)) as u32;
        let prior_in_flight = in_flight.saturating_add(acked_bytes);
        let low_flight = rs.is_app_limited && prior_in_flight <= 4 * self.current_mtu;

        self.state.on_ack(
            now_us,
            rtt_sample_us,
            srtt_us,
            acked_pkts,
            mss,
            rs.rate_bps,
            rs.is_app_limited,
            low_flight,
        );
    }

    fn on_packet_lost(
        &mut self,
        _lost_bytes: u16,
        packet_number: u64,
        space: SpaceId,
        _now: Instant,
    ) {
        if space == SpaceId::Data {
            self.rate_sampler.on_packet_lost(packet_number);
        }
    }

    fn on_packet_discarded(&mut self, _bytes: u16, packet_number: u64, space: SpaceId) {
        if space == SpaceId::Data {
            self.rate_sampler.on_packet_discarded(packet_number);
        }
    }

    fn on_congestion_event(
        &mut self,
        now: Instant,
        _sent: Instant,
        is_persistent_congestion: bool,
        _is_ecn: bool,
        _lost_bytes: u64,
        _largest_lost: u64,
        space: SpaceId,
    ) {
        if space != SpaceId::Data && !is_persistent_congestion {
            return;
        }
        let now_us = self.now_us(now);
        self.state.on_loss(now_us, is_persistent_congestion);
    }

    fn on_mtu_update(&mut self, new_mtu: u16) {
        self.current_mtu = u64::from(new_mtu);
    }

    fn window(&self) -> u64 {
        let pkts = (self.state.cwnd_q10 >> 10).max(u64::from(COPA_V5_MIN_CWND_PKTS));
        pkts.saturating_mul(self.current_mtu)
    }

    fn metrics(&self) -> ControllerMetrics {
        let pacing = self.state.pacing_rate_bps(self.mss());
        let bw_bps = self.state.bw_ewma_bps;
        ControllerMetrics {
            congestion_window: self.window(),
            ssthresh: None,
            pacing_rate: (pacing > 0).then_some(pacing),
            bandwidth_estimate: (bw_bps > 0).then_some(bw_bps.saturating_mul(8)),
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
