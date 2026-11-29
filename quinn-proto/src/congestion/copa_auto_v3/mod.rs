//! Copa-Auto v3: first-principles online `delta` selection for Copa.
//!
//! Implements the two-regime fusion of unbiased trimmed-mean `ProbeBW` (Scheme A) and passive
//! multi-scale Queue-Diffusion (Scheme B) over a pure Copa + `PROBE_EMPTY` + AIMD-`delta` +
//! loss-insensitive core:
//! - [`CopaAutoV3Variant::Hybrid`] (`copa-auto-v3`, default): passive Scheme B during steady
//!   cruise, firing Scheme A `ProbeBW` strictly on demand (cold start, 1-RTT-gated idle wakeup,
//!   high-jitter under-utilization, post-`j`-jump).
//! - [`CopaAutoV3Variant::ProbeBw`] (`copa-auto-v3a`): periodic + under-utilization gentle
//!   `1.25x`/`0.80x` `ProbeBW` estimating mean capacity `mu_hat` and Kingman `k`.
//! - [`CopaAutoV3Variant::Diffusion`] (`copa-auto-v3b`): pure passive multi-scale queue
//!   diffusion across `10/40/160 ms` bins with zero `ProbeBW`.

use std::any::Any;
use std::sync::{Arc, OnceLock};

use super::{BASE_DATAGRAM_SIZE, Controller, ControllerFactory, ControllerMetrics};
use crate::connection::RttEstimator;
use crate::packet::SpaceId;
use crate::{Duration, Instant};

mod core;
mod math;
mod rate_sampler;
#[cfg(test)]
mod tests;

use self::core::{
    COPA_V3_DELTA_INIT_Q20, COPA_V3_DELTA_MAX_Q20, COPA_V3_DELTA_MIN_Q20, COPA_V3_MIN_CWND_PKTS,
    CopaV3Cfg, CopaV3State, ProbeBoard,
};
pub use self::core::{CopaAutoV3Phase, CopaAutoV3Variant};
use self::math::COPA_DELTA_ONE;
use self::rate_sampler::RateSampler;

static DEFAULT_EPOCH: OnceLock<Instant> = OnceLock::new();

fn default_epoch(now: Instant) -> Instant {
    *DEFAULT_EPOCH.get_or_init(|| now)
}

/// Online physical estimates and controller state exposed by [`CopaAutoV3::estimate`]
#[derive(Debug, Clone, Copy)]
pub struct CopaAutoV3Estimate {
    /// Current base RTT `R0` in microseconds (`0` before the first sample)
    pub base_rtt_us: u64,
    /// Estimated link jitter floor `j` in microseconds (`None` until calibrated or fixed)
    pub jitter_us: Option<u64>,
    /// Estimated Kingman burst-to-capacity ratio `k = c / mu` in microseconds
    pub k_us: u64,
    /// Estimated bottleneck utilization `rho` in `[0, 1]`
    pub rho: f64,
    /// Estimated dimensionless burstiness `c_i`
    pub c: f64,
    /// Closed-form optimal queueing target `d_{q,theta}*` in microseconds
    pub dq_target_us: u64,
    /// Active Copa latency factor `delta`
    pub delta: f64,
    /// Unbiased trimmed-mean bottleneck capacity estimate `mu_hat` in bytes/s (`0` if unset)
    pub mu_hat_bps: u64,
    /// Latest multi-scale queue-diffusion rate `v_W = rho * k` in microseconds
    pub diff_vw_us: u64,
    /// Active phase of the `copa-auto-v3` state machine
    pub phase: CopaAutoV3Phase,
    /// Whether delay-only TCPCOOP competitive mode is currently active
    pub competitive: bool,
}

/// Configuration for [`CopaAutoV3`]
#[derive(Debug, Clone)]
pub struct CopaAutoV3Config {
    initial_window: u64,
    variant: CopaAutoV3Variant,
    mode_switching: bool,
    jitter_us: i32,
    theta_milli: u32,
    init_delta_q20: u32,
    probe_epoch: Option<Instant>,
    board: Arc<ProbeBoard>,
}

impl CopaAutoV3Config {
    /// `copa-auto-v3` with competitive mode off (`copa-auto-v3-nc`)
    pub fn copa_auto_v3_nc() -> Self {
        let mut cfg = Self::default();
        cfg.mode_switching(false);
        cfg
    }

    /// `copa-auto-v3a`: Scheme A unbiased-mean `ProbeBW`, competitive mode on
    pub fn copa_auto_v3a() -> Self {
        let mut cfg = Self::default();
        cfg.variant(CopaAutoV3Variant::ProbeBw);
        cfg
    }

    /// `copa-auto-v3a-nc`: Scheme A unbiased-mean `ProbeBW`, competitive mode off
    pub fn copa_auto_v3a_nc() -> Self {
        let mut cfg = Self::copa_auto_v3a();
        cfg.mode_switching(false);
        cfg
    }

    /// `copa-auto-v3b`: Scheme B passive multi-scale Queue-Diffusion, competitive mode on
    pub fn copa_auto_v3b() -> Self {
        let mut cfg = Self::default();
        cfg.variant(CopaAutoV3Variant::Diffusion);
        cfg
    }

    /// `copa-auto-v3b-nc`: Scheme B passive multi-scale Queue-Diffusion, competitive mode off
    pub fn copa_auto_v3b_nc() -> Self {
        let mut cfg = Self::copa_auto_v3b();
        cfg.mode_switching(false);
        cfg
    }

    /// Initial congestion window in bytes
    pub fn initial_window(&mut self, value: u64) -> &mut Self {
        self.initial_window = value;
        self
    }

    /// Select the `copa-auto-v3` estimation variant ([`CopaAutoV3Variant::Hybrid`] by default)
    pub fn variant(&mut self, value: CopaAutoV3Variant) -> &mut Self {
        self.variant = value;
        self
    }

    /// Enable or disable delay-only TCPCOOP competitive mode (`true` by default)
    pub fn mode_switching(&mut self, value: bool) -> &mut Self {
        self.mode_switching = value;
        self
    }

    /// Fixed jitter floor in microseconds (`< 0` probes online via `PROBE_EMPTY`; `>= 0` fixes `j`)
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

    /// Initial `delta` before the first outer-loop update (`0.5` by default)
    pub fn init_delta(&mut self, delta: f64) -> &mut Self {
        assert!(delta > 0.0 && delta.is_finite(), "delta must be positive");
        let q20 = (delta * COPA_DELTA_ONE as f64)
            .round()
            .clamp(f64::from(COPA_V3_DELTA_MIN_Q20), f64::from(COPA_V3_DELTA_MAX_Q20));
        self.init_delta_q20 = q20 as u32;
        self
    }

    /// Align `PROBE_EMPTY` slots on `epoch` instead of a process-wide instant (for deterministic tests)
    #[doc(hidden)]
    pub fn probe_epoch(&mut self, epoch: Option<Instant>) -> &mut Self {
        self.probe_epoch = epoch;
        self
    }
}

impl Default for CopaAutoV3Config {
    fn default() -> Self {
        Self {
            initial_window: 14720.clamp(2 * BASE_DATAGRAM_SIZE, 10 * BASE_DATAGRAM_SIZE),
            variant: CopaAutoV3Variant::Hybrid,
            mode_switching: true,
            jitter_us: -1,
            theta_milli: 500,
            init_delta_q20: COPA_V3_DELTA_INIT_Q20,
            probe_epoch: None,
            board: Arc::default(),
        }
    }
}

impl ControllerFactory for CopaAutoV3Config {
    fn build(self: Arc<Self>, now: Instant, current_mtu: u16) -> Box<dyn Controller> {
        Box::new(CopaAutoV3::new(self, now, current_mtu))
    }
}

/// Copa-Auto v3 congestion controller
#[derive(Debug, Clone)]
pub struct CopaAutoV3 {
    config: Arc<CopaAutoV3Config>,
    epoch: Instant,
    current_mtu: u64,
    state: CopaV3State,
    rate_sampler: RateSampler,
    has_packet_sent: bool,
    batch_acked_bytes: u64,
    batch_largest_pn: Option<u64>,
    batch_latest_rtt: Option<Duration>,
    batch_srtt: Duration,
    batch_app_limited: bool,
}

impl CopaAutoV3 {
    /// Construct a [`CopaAutoV3`] controller using `config`, current time `now`, and `current_mtu`
    pub fn new(config: Arc<CopaAutoV3Config>, now: Instant, current_mtu: u16) -> Self {
        let epoch = config.probe_epoch.unwrap_or_else(|| default_epoch(now));
        let mtu = u64::from(current_mtu).max(536);
        let init_pkts = ((config.initial_window / mtu) as u32).max(10);
        let now_us = now.saturating_duration_since(epoch).as_micros() as u64;
        let cfg = CopaV3Cfg {
            variant: config.variant,
            mode_switching: config.mode_switching,
            jitter_us: config.jitter_us,
            theta_milli: config.theta_milli,
            init_delta_q20: config.init_delta_q20,
        };
        Self {
            config,
            epoch,
            current_mtu: u64::from(current_mtu),
            state: CopaV3State::new(cfg, now_us, init_pkts),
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
    pub fn estimate(&self) -> CopaAutoV3Estimate {
        CopaAutoV3Estimate {
            base_rtt_us: self.state.base_rtt_us,
            jitter_us: self.state.has_jitter.then_some(self.state.jitter_us),
            k_us: self.state.k_us,
            rho: f64::from(self.state.rho_milli) / 1000.0,
            c: f64::from(self.state.c_milli) / 1000.0,
            dq_target_us: self.state.dq_target_us,
            delta: f64::from(self.state.delta_q20) / COPA_DELTA_ONE as f64,
            mu_hat_bps: self.state.mu_hat_bps,
            diff_vw_us: self.state.diff_vw_us,
            phase: self.state.phase,
            competitive: self.state.competitive,
        }
    }

    /// Active `delta` parameter
    pub fn delta(&self) -> f64 {
        f64::from(self.state.delta_q20) / COPA_DELTA_ONE as f64
    }

    /// Current queueing delay `d_q = standing_rtt - base_rtt`
    pub fn queueing_delay(&self) -> Duration {
        Duration::from_micros(self.state.dq_us)
    }

    /// Current base RTT estimate `R0`, `None` before the first ACK
    pub fn min_rtt(&self) -> Option<Duration> {
        (self.state.base_rtt_us > 0).then(|| Duration::from_micros(self.state.base_rtt_us))
    }

    /// Whether delay-only TCPCOOP competitive mode is currently active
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
        now.saturating_duration_since(self.epoch).as_micros() as u64
    }

    #[inline]
    fn mss(&self) -> u32 {
        (self.current_mtu as u32).max(536)
    }
}

impl Controller for CopaAutoV3 {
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
            Some(&self.config.board),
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

    fn on_spurious_congestion_event(&mut self) {
        self.state.on_spurious_loss();
    }

    fn on_mtu_update(&mut self, new_mtu: u16) {
        self.current_mtu = u64::from(new_mtu);
    }

    fn window(&self) -> u64 {
        let pkts = (self.state.cwnd_q10 >> 10).max(u64::from(COPA_V3_MIN_CWND_PKTS));
        pkts.saturating_mul(self.current_mtu)
    }

    fn metrics(&self) -> ControllerMetrics {
        let pacing = self.state.pacing_rate_bps(self.mss());
        let bw_bps = if self.state.mu_hat_bps > 0 {
            self.state.mu_hat_bps
        } else {
            self.state.bw_ewma_bps
        };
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
