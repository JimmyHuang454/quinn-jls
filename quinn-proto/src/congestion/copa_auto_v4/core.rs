//! Copa-Auto v4 core congestion control state machine.
//!
//! Ported 1:1 from `copa_auto_v4.h` in `copa-delta-repro`.

use std::sync::atomic::{AtomicU64, Ordering};

use super::math::{
    COPA_LN2_Q16, COPA_Q16_SHIFT, copa_exp_q16, copa_ln_ratio_q16, copa_target_dq_us, int_sqrt64,
};

pub(super) const COPA_V4_MIN_CWND_PKTS: u32 = 4;
pub(super) const COPA_V4_MAX_CWND_PKTS: u32 = 1_000_000;
pub(super) const COPA_V4_MAX_JITTER_US: u64 = 20_000;
pub(super) const COPA_V4_MIN_RTT_WIN_US: u64 = 10_000_000;
pub(super) const COPA_V4_EMPTY_PERIOD_US: u64 = 15_000_000;
pub(super) const COPA_V4_DELTA_MIN_Q20: u32 = 1049;
pub(super) const COPA_V4_DELTA_MAX_Q20: u32 = 524_288;
pub(super) const COPA_V4_DELTA_INIT_Q20: u32 = 524_288;
const COPA_V4_MAX_STEP_Q16: i64 = 2 * COPA_LN2_Q16;
const COPA_V4_RATE_RING_SZ: usize = 20;

/// Active phase of the `copa-auto-v4` state machine
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CopaAutoV4Phase {
    /// Normal Copa cruise (outer-loop `d_{q,theta}*` and AIMD on `1/delta`)
    Cruise = 0,
    /// Two-stage drain/calibration phase measuring `R0` and `j`
    ProbeEmpty = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Direction {
    None = 0,
    Up = 1,
    Down = 2,
}

#[derive(Debug, Clone, Copy, Default)]
struct MinMaxSample {
    t: u64,
    v: u64,
}

/// Kathleen Nichols 3-sample windowed min/max filter
#[derive(Debug, Clone, Default)]
pub(super) struct MinMax {
    s: [MinMaxSample; 3],
    init: bool,
}

impl MinMax {
    #[inline]
    pub(super) fn get(&self) -> u64 {
        if self.init { self.s[0].v } else { 0 }
    }

    #[inline]
    pub(super) fn reset(&mut self, t: u64, v: u64) {
        self.s = [MinMaxSample { t, v }; 3];
        self.init = true;
    }

    #[inline]
    fn subwin(&mut self, win: u64, t: u64, v: u64) {
        let dt = t.saturating_sub(self.s[0].t);
        if dt > win {
            self.s[0] = self.s[1];
            self.s[1] = self.s[2];
            self.s[2] = MinMaxSample { t, v };
            if t >= self.s[0].t && (t - self.s[0].t) > win {
                self.s[0] = self.s[1];
                self.s[1] = self.s[2];
                self.s[2] = MinMaxSample { t, v };
            }
        } else if self.s[1].t == self.s[0].t && dt > win / 4 {
            self.s[1] = MinMaxSample { t, v };
            self.s[2] = MinMaxSample { t, v };
        } else if self.s[2].t == self.s[1].t && dt > win / 2 {
            self.s[2] = MinMaxSample { t, v };
        }
    }

    #[inline]
    pub(super) fn update_min(&mut self, win: u64, t: u64, v: u64) -> u64 {
        if !self.init || v <= self.s[0].v || t.saturating_sub(self.s[2].t) > win {
            self.reset(t, v);
            return v;
        }
        if v <= self.s[1].v {
            self.s[1] = MinMaxSample { t, v };
            self.s[2] = MinMaxSample { t, v };
        } else if v <= self.s[2].v {
            self.s[2] = MinMaxSample { t, v };
        }
        self.subwin(win, t, v);
        self.s[0].v
    }

    #[inline]
    pub(super) fn update_max(&mut self, win: u64, t: u64, v: u64) -> u64 {
        if !self.init || v >= self.s[0].v || t.saturating_sub(self.s[2].t) > win {
            self.reset(t, v);
            return v;
        }
        if v >= self.s[1].v {
            self.s[1] = MinMaxSample { t, v };
            self.s[2] = MinMaxSample { t, v };
        } else if v >= self.s[2].v {
            self.s[2] = MinMaxSample { t, v };
        }
        self.subwin(win, t, v);
        self.s[0].v
    }
}

/// Lightweight cross-flow board to align periodic `PROBE_EMPTY` slots on the same host/config
#[derive(Debug, Default)]
pub(super) struct ProbeBoard {
    slot_req: [AtomicU64; 4],
}

impl ProbeBoard {
    #[inline]
    pub(super) fn is_requested(&self, slot: u64) -> bool {
        self.slot_req[(slot & 3) as usize].load(Ordering::Relaxed) == slot + 1
    }

    #[inline]
    pub(super) fn request(&self, slot: u64) {
        self.slot_req[(slot & 3) as usize].fetch_max(slot + 1, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct CopaV4Cfg {
    pub(super) mode_switching: bool,
    pub(super) jitter_us: i32,
    pub(super) theta_milli: u32,
    pub(super) init_delta_q20: u32,
}

#[derive(Debug, Clone)]
pub(super) struct CopaV4State {
    pub(super) cfg: CopaV4Cfg,

    // Core Copa state
    pub(super) cwnd_q10: u64,
    pub(super) delta_q20: u32,
    pub(super) delta_run_q20: u32,
    pub(super) velocity: u32,
    direction: Direction,
    same_direction: u32,
    last_rec_time_us: u64,
    last_rec_cwnd_q10: u64,
    pub(super) slow_start: bool,
    ss_confirm_since_us: u64,
    ss_high_dq_acks: u32,
    ss_high_dq_since_us: u64,
    dec_round_start_us: u64,
    dec_round_floor_q10: u64,

    // RTT & flow state
    pub(super) win_rtt_min: MinMax,
    pub(super) recent_rtt_min: MinMax,
    pub(super) rtt_standing: MinMax,
    pub(super) rtt_max: MinMax,
    pub(super) recent_cwnd_max: MinMax,
    pub(super) base_rtt_us: u64,
    pub(super) standing_us: u64,
    pub(super) srtt_us: u64,
    pub(super) dq_us: u64,
    last_time_us: u64,
    loaded_since_us: u64,
    last_loaded_ack_us: u64,
    last_ack_app_limited: bool,
    pub(super) bw_ewma_bps: u64,
    pub(super) recent_deliv_bps: u64,
    pub(super) peak_bdp_q10: u64,
    pub(super) last_mss: u32,

    // Competitive mode (delay-triggered TCPCOOP only; never loss-triggered)
    pub(super) competitive: bool,
    last_nearly_empty_us: u64,
    last_comp_backoff_us: u64,

    // Estimated physical parameters (R0, j, k, dq*)
    pub(super) has_jitter: bool,
    pub(super) first_empty_done: bool,
    pub(super) jitter_us: u64,
    log_k_q16: i64,
    pub(super) has_k: bool,
    pub(super) k_us: u64,
    pub(super) dq_target_us: u64,
    pub(super) last_k1_us: u64,
    pub(super) last_k4_us: u64,

    // Phase & two-stage PROBE_EMPTY state
    pub(super) phase: CopaAutoV4Phase,
    pub(super) empty_stage: u8,
    empty_is_aligned: bool,
    empty_is_anomaly: bool,
    phase_start_us: u64,
    phase_deadline_us: u64,
    saved_cwnd_q10: u64,
    saved_bw_bps: u64,
    pub(super) empty_ref_bw_bps: u64,
    pub(super) phase_pacing_bps: u64,
    empty_min_rtt_us: u64,
    empty_round_min_us: u64,
    empty_prev_round_min_us: u64,
    empty_round_start_us: u64,
    empty_rounds: u32,
    empty_flat_rounds: u32,
    empty_prev_cum_min_us: u64,
    empty_no_drop_rounds: u32,
    empty_first_round_min_us: u64,
    empty_sample_start_us: u64,
    empty_sample_until_us: u64,
    empty_stand_sum_us: u64,
    empty_stand_cnt: u32,
    last_empty_slot: u64,
    has_empty_slot: bool,
    last_anomaly_probe_us: u64,
    anomaly_fail_streak: u8,
    base_shift_since_us: u64,
    passive_j_at_us: u64,
    j_jump_round_start_us: u64,
    j_jump_dq_sum_us: u64,
    j_jump_dq_cnt: u32,
    j_jump_rounds: u32,

    // Passive empty-pipe observer (app-limited / low-flight)
    low_win_start_us: u64,
    low_min_us: u64,
    low_samples: u32,
    low_dq_sum_us: u64,
    low_windows: u32,
    raised_min_us: u64,
    raised_windows: u32,

    // Multi-scale detrended delivery-rate dispersion (k estimator)
    rate_ring: [u64; COPA_V4_RATE_RING_SZ],
    dt_ring: [u64; COPA_V4_RATE_RING_SZ],
    rate_cnt: usize,
    rate_head: usize,
    rate_bin_start_us: u64,
    rate_bin_bytes: u64,
    rate_bin_dirty: bool,
    rate_bin_min_dq_us: u64,
    rate_bin_min_cwnd_q10: u64,
    rate_bin_max_cwnd_q10: u64,
    rate_suppress_until_us: u64,

    // Outer 4-RTT update cycle
    cycle_round_start_us: u64,
    cycle_rounds: u32,
    cycle_dirty: bool,
    cycle_dq_sum_us: u64,
    cycle_acks: u64,
    low_j_streak: u32,
    low_j_sum_us: u64,
}

impl CopaV4State {
    pub(super) fn new(mut cfg: CopaV4Cfg, now_us: u64, init_cwnd_pkts: u32) -> Self {
        let cwnd = u64::from(init_cwnd_pkts.max(COPA_V4_MIN_CWND_PKTS));
        if cfg.theta_milli < 10 || cfg.theta_milli > 995 {
            cfg.theta_milli = 500;
        }
        if cfg.init_delta_q20 < COPA_V4_DELTA_MIN_Q20 || cfg.init_delta_q20 > COPA_V4_DELTA_MAX_Q20 {
            cfg.init_delta_q20 = COPA_V4_DELTA_INIT_Q20;
        }

        let fixed_j = cfg.jitter_us >= 0;
        let fixed_j_us = if cfg.jitter_us > 0 {
            u64::from(cfg.jitter_us as u32).min(100_000)
        } else {
            0
        };

        Self {
            cfg,
            cwnd_q10: cwnd << 10,
            delta_q20: cfg.init_delta_q20,
            delta_run_q20: 0,
            velocity: 1,
            direction: Direction::None,
            same_direction: 0,
            last_rec_time_us: 0,
            last_rec_cwnd_q10: 0,
            slow_start: true,
            ss_confirm_since_us: 0,
            ss_high_dq_acks: 0,
            ss_high_dq_since_us: 0,
            dec_round_start_us: 0,
            dec_round_floor_q10: 0,
            win_rtt_min: MinMax::default(),
            recent_rtt_min: MinMax::default(),
            rtt_standing: MinMax::default(),
            rtt_max: MinMax::default(),
            recent_cwnd_max: MinMax::default(),
            base_rtt_us: 0,
            standing_us: 0,
            srtt_us: 0,
            dq_us: 0,
            last_time_us: now_us,
            loaded_since_us: 0,
            last_loaded_ack_us: 0,
            last_ack_app_limited: false,
            bw_ewma_bps: 0,
            recent_deliv_bps: 0,
            peak_bdp_q10: 0,
            last_mss: 1448,
            competitive: false,
            last_nearly_empty_us: now_us,
            last_comp_backoff_us: 0,
            has_jitter: fixed_j,
            first_empty_done: fixed_j,
            jitter_us: if fixed_j { fixed_j_us } else { 0 },
            log_k_q16: 0,
            has_k: false,
            k_us: 0,
            dq_target_us: 0,
            last_k1_us: 0,
            last_k4_us: 0,
            phase: CopaAutoV4Phase::Cruise,
            empty_stage: 0,
            empty_is_aligned: false,
            empty_is_anomaly: false,
            phase_start_us: 0,
            phase_deadline_us: 0,
            saved_cwnd_q10: 0,
            saved_bw_bps: 0,
            empty_ref_bw_bps: 0,
            phase_pacing_bps: 0,
            empty_min_rtt_us: 0,
            empty_round_min_us: 0,
            empty_prev_round_min_us: 0,
            empty_round_start_us: 0,
            empty_rounds: 0,
            empty_flat_rounds: 0,
            empty_prev_cum_min_us: 0,
            empty_no_drop_rounds: 0,
            empty_first_round_min_us: 0,
            empty_sample_start_us: 0,
            empty_sample_until_us: 0,
            empty_stand_sum_us: 0,
            empty_stand_cnt: 0,
            last_empty_slot: 0,
            has_empty_slot: false,
            last_anomaly_probe_us: 0,
            anomaly_fail_streak: 0,
            base_shift_since_us: 0,
            passive_j_at_us: 0,
            j_jump_round_start_us: 0,
            j_jump_dq_sum_us: 0,
            j_jump_dq_cnt: 0,
            j_jump_rounds: 0,
            low_win_start_us: 0,
            low_min_us: 0,
            low_samples: 0,
            low_dq_sum_us: 0,
            low_windows: 0,
            raised_min_us: 0,
            raised_windows: 0,
            rate_ring: [0; COPA_V4_RATE_RING_SZ],
            dt_ring: [0; COPA_V4_RATE_RING_SZ],
            rate_cnt: 0,
            rate_head: 0,
            rate_bin_start_us: 0,
            rate_bin_bytes: 0,
            rate_bin_dirty: false,
            rate_bin_min_dq_us: 0,
            rate_bin_min_cwnd_q10: 0,
            rate_bin_max_cwnd_q10: 0,
            rate_suppress_until_us: 0,
            cycle_round_start_us: now_us,
            cycle_rounds: 0,
            cycle_dirty: false,
            cycle_dq_sum_us: 0,
            cycle_acks: 0,
            low_j_streak: 0,
            low_j_sum_us: 0,
        }
    }

    #[inline]
    fn fixed_j(&self) -> bool {
        self.cfg.jitter_us >= 0
    }

    #[inline]
    fn reset_velocity(&mut self) {
        self.velocity = 1;
        self.direction = Direction::None;
        self.same_direction = 0;
        self.last_rec_time_us = 0;
    }

    #[inline]
    fn reset_cycle(&mut self, now_us: u64) {
        self.cycle_round_start_us = now_us;
        self.cycle_rounds = 0;
        self.cycle_dirty = false;
        self.cycle_dq_sum_us = 0;
        self.cycle_acks = 0;
    }

    #[inline]
    fn reset_dispersion(&mut self) {
        self.rate_cnt = 0;
        self.rate_head = 0;
        self.rate_bin_start_us = 0;
        self.rate_bin_bytes = 0;
        self.rate_bin_dirty = false;
        self.rate_bin_min_dq_us = 0;
        self.rate_bin_min_cwnd_q10 = 0;
        self.rate_bin_max_cwnd_q10 = 0;
        self.last_k1_us = 0;
        self.last_k4_us = 0;
    }

    /// Unified base-RTT upward transition: resets stale R0-dependent state cleanly
    #[inline]
    fn commit_base_rtt(&mut self, now_us: u64, new_base: u64) {
        self.base_rtt_us = new_base;
        self.win_rtt_min.reset(now_us, new_base);
        self.recent_rtt_min.reset(now_us, new_base);
        self.competitive = false;
        self.last_nearly_empty_us = now_us;
        self.base_shift_since_us = 0;
        self.anomaly_fail_streak = 0;
        self.k_us = 0;
        self.has_k = false;
        self.log_k_q16 = 0;
        self.dq_target_us = 0;
        self.delta_run_q20 = 0;
        self.delta_q20 = self.cfg.init_delta_q20;
        self.reset_dispersion();
        self.reset_cycle(now_us);
    }

    /// Module 1: Multi-scale detrended delivery-rate dispersion (Props. 1-3).
    /// Computes `k_hat = (4*k4 - k1)/3` from chronologically unwrapped `rate_ring[0..n-1]`.
    pub(super) fn compute_dispersion_k(&mut self) -> Option<u64> {
        let n = self.rate_cnt;
        if !(10..=COPA_V4_RATE_RING_SZ).contains(&n) {
            return None;
        }

        let mut r = [0u64; COPA_V4_RATE_RING_SZ];
        let mut r_sum: u128 = 0;
        let mut dt_sum: u128 = 0;
        let start = (self.rate_head + COPA_V4_RATE_RING_SZ - n) % COPA_V4_RATE_RING_SZ;
        for i in 0..n {
            let idx = (start + i) % COPA_V4_RATE_RING_SZ;
            r[i] = self.rate_ring[idx];
            r_sum += u128::from(r[i]);
            dt_sum += u128::from(self.dt_ring[idx]);
        }

        let r_mean = (r_sum / (n as u128)) as u64;
        let dt_mean_us = (dt_sum / (n as u128)) as u64;
        if r_mean == 0 || dt_mean_us == 0 {
            return None;
        }

        let mut x = [0i64; COPA_V4_RATE_RING_SZ];
        let mut x_sum: i64 = 0;
        for i in 0..n {
            let x_q10 = ((u128::from(r[i]) << 10) / u128::from(r_mean)).min(4096) as i64;
            x[i] = x_q10;
            x_sum += x_q10;
        }

        let x_bar = x_sum / (n as i64);
        let n_i = n as i64;
        let s_uu = (n_i * (n_i * n_i - 1)) / 3;
        let mut s_ux: i64 = 0;
        for (i, &xi) in x[..n].iter().enumerate() {
            let u_i = 2 * (i as i64) - (n_i - 1);
            s_ux += u_i * xi;
        }

        let mut e = [0i64; COPA_V4_RATE_RING_SZ];
        let mut sum1: u64 = 0;
        for i in 0..n {
            let u_i = 2 * (i as i64) - (n_i - 1);
            let trend = (s_ux * u_i) / s_uu;
            e[i] = (x[i] - x_bar - trend).clamp(-2048, 2048);
            sum1 += (e[i] * e[i]) as u64;
        }

        let cv2_1_q20 = sum1 / ((n - 2) as u64);
        let k1_us = ((u128::from(dt_mean_us) * u128::from(cv2_1_q20)) >> 21) as u64;

        let m = n - 3;
        let mut sum4: u64 = 0;
        for i in 0..m {
            let b4 = e[i] + e[i + 1] + e[i + 2] + e[i + 3];
            sum4 += (b4 * b4) as u64;
        }
        let cv2_4_q20 =
            ((u128::from(sum4) * (n as u128)) / (16u128 * (m as u128) * ((n - 4) as u128))) as u64;
        let mut k4_us = ((u128::from(dt_mean_us) * u128::from(cv2_4_q20)) >> 19) as u64;
        if cv2_4_q20 <= 2621 {
            k4_us = 0;
        }

        let mut k_est = if 4 * k4_us > k1_us {
            (4 * k4_us - k1_us) / 3
        } else {
            0
        };
        k_est = k_est.min(2 * k4_us).min(1_000_000);

        self.last_k1_us = k1_us;
        self.last_k4_us = k4_us;
        Some(k_est)
    }

    #[inline]
    pub(super) fn push_rate_bin(&mut self, rate_bps: u64, dt_us: u64) {
        self.rate_ring[self.rate_head] = rate_bps;
        self.dt_ring[self.rate_head] = dt_us;
        self.rate_head = (self.rate_head + 1) % COPA_V4_RATE_RING_SZ;
        if self.rate_cnt < COPA_V4_RATE_RING_SZ {
            self.rate_cnt += 1;
        }
    }

    /// Smooth `k_us` in log domain (`beta = 0.25`); tiny `k_sample` decays geometrically to 0
    fn smooth_k(&mut self, k_sample_us: u64) {
        if k_sample_us < 15 {
            if !self.has_k || self.k_us <= 20 {
                self.k_us = 0;
                self.has_k = false;
                self.log_k_q16 = 0;
            } else {
                self.k_us = (self.k_us * 7) / 10;
                if self.k_us <= 20 {
                    self.k_us = 0;
                    self.has_k = false;
                    self.log_k_q16 = 0;
                } else {
                    self.log_k_q16 = copa_ln_ratio_q16(self.k_us, 1);
                }
            }
            return;
        }

        let clamped = k_sample_us.clamp(15, 1_000_000);
        let lk = copa_ln_ratio_q16(clamped, 1);
        if !self.has_k {
            self.log_k_q16 = lk;
            self.has_k = true;
        } else {
            self.log_k_q16 = (3 * self.log_k_q16 + lk) / 4;
        }
        self.k_us = (copa_exp_q16(self.log_k_q16) >> COPA_Q16_SHIFT).max(15);
    }

    #[inline]
    pub(super) fn pacing_rate_bps(&self, mss: u32) -> u64 {
        if self.phase != CopaAutoV4Phase::Cruise && self.phase_pacing_bps > 0 {
            return self.phase_pacing_bps;
        }
        if self.standing_us == 0 {
            return 0;
        }
        let cwnd_bytes = (self.cwnd_q10 * u64::from(mss)) >> 10;
        ((u128::from(cwnd_bytes) * 2_000_000u128) / u128::from(self.standing_us)) as u64
    }

    /// Loss handler: default mode is 100% no-op except RTO persistent congestion
    pub(super) fn on_loss(&mut self, now_us: u64, persistent: bool) {
        if persistent {
            self.phase = CopaAutoV4Phase::Cruise;
            self.phase_pacing_bps = 0;
            self.competitive = false;
            self.last_nearly_empty_us = now_us;
            self.cwnd_q10 = u64::from(COPA_V4_MIN_CWND_PKTS) << 10;
            self.slow_start = true;
            self.ss_confirm_since_us = 0;
            self.ss_high_dq_acks = 0;
            self.ss_high_dq_since_us = 0;
            self.loaded_since_us = 0;
            self.peak_bdp_q10 = 0;
            self.reset_velocity();
            self.reset_dispersion();
            self.reset_cycle(now_us);
            return;
        }

        if !self.competitive {
            return;
        }

        if self.last_comp_backoff_us > 0 && now_us < self.last_comp_backoff_us + self.srtt_us {
            return;
        }
        self.delta_q20 = (self.delta_q20 * 2).min(COPA_V4_DELTA_MAX_Q20);
        self.last_comp_backoff_us = now_us;
    }

    /// Passive empty-pipe observer for low-flight / app-limited / post-idle ACKs
    fn observe_empty(&mut self, now_us: u64, rtt_us: u64, low_flight: bool) {
        let base = self.base_rtt_us;
        if base == 0 {
            return;
        }
        let span = (base / 2).max(1000);
        if !low_flight || self.low_samples == 0 || now_us > self.low_win_start_us + 2 * span {
            self.low_samples = 0;
            self.low_win_start_us = now_us;
            self.low_min_us = rtt_us;
        }
        if !low_flight {
            return;
        }

        self.low_min_us = self.low_min_us.min(rtt_us);
        self.low_samples += 1;
        if self.low_samples < 2 || now_us < self.low_win_start_us + span {
            return;
        }
        self.low_samples = 0;

        if self.low_min_us > base + self.jitter_us + (base / 5).max(5000) {
            self.raised_min_us = if self.raised_windows > 0 {
                self.raised_min_us.min(self.low_min_us)
            } else {
                self.low_min_us
            };
            self.raised_windows += 1;
            if self.raised_windows >= 3 {
                self.raised_windows = 0;
                self.commit_base_rtt(now_us, self.raised_min_us);
            }
            return;
        }

        self.raised_windows = 0;
        if self.fixed_j() {
            return;
        }

        self.low_dq_sum_us += self.low_min_us.saturating_sub(base);
        self.low_windows += 1;
        if self.low_windows >= 3 {
            let j = (self.low_dq_sum_us / u64::from(self.low_windows)).min(COPA_V4_MAX_JITTER_US);
            self.jitter_us = if self.has_jitter {
                (3 * self.jitter_us + j) / 4
            } else {
                j
            };
            self.has_jitter = true;
            self.first_empty_done = true;
            self.low_j_streak = 0;
            self.low_j_sum_us = 0;
            self.passive_j_at_us = now_us;
            self.low_windows = 0;
            self.low_dq_sum_us = 0;
        }
    }

    /// Start two-stage `PROBE_EMPTY` (Prop. 4)
    pub(super) fn start_probe_empty(
        &mut self,
        now_us: u64,
        mss: u32,
        aligned: bool,
        anomaly: bool,
    ) {
        let srtt = self.srtt_us.max(10_000);
        let base = if self.base_rtt_us > 0 {
            self.base_rtt_us
        } else {
            srtt
        };
        let cwnd_bytes = (self.cwnd_q10 * u64::from(mss)) >> 10;
        let cwnd_rate =
            ((u128::from(cwnd_bytes) * 1_000_000u128) / u128::from(self.standing_us.max(base)))
                as u64;
        let mut tight_bw = self.bw_ewma_bps;
        if self.recent_deliv_bps > 0 && (tight_bw == 0 || self.recent_deliv_bps < tight_bw) {
            tight_bw = self.recent_deliv_bps;
        }
        let ref_bw = if tight_bw > 0 {
            tight_bw.min((cwnd_rate * 3) / 2)
        } else {
            cwnd_rate
        };
        let min_rate = (u64::from(COPA_V4_MIN_CWND_PKTS) * u64::from(mss) * 1_000_000) / srtt;

        self.phase = CopaAutoV4Phase::ProbeEmpty;
        self.empty_is_aligned = aligned;
        self.empty_is_anomaly = anomaly;
        self.phase_start_us = now_us;
        self.saved_cwnd_q10 = self.cwnd_q10;
        self.saved_bw_bps = self.bw_ewma_bps;
        self.empty_ref_bw_bps = ref_bw;

        let dur = if anomaly || !self.first_empty_done {
            let max_dur = if anomaly {
                (4 * srtt).clamp(700_000, 2_000_000)
            } else {
                700_000
            };
            self.empty_stage = 2;
            self.phase_pacing_bps = ((ref_bw * 75) / 100).max(min_rate);
            (6 * srtt).clamp(180_000, max_dur)
        } else {
            self.empty_stage = 1;
            self.phase_pacing_bps = ((ref_bw * 90) / 100).max(min_rate);
            (6 * srtt).clamp(180_000, 1_200_000)
        };
        self.phase_deadline_us = now_us + dur;

        self.empty_min_rtt_us = 0;
        self.empty_round_min_us = 0;
        self.empty_prev_round_min_us = 0;
        self.empty_round_start_us = now_us;
        self.empty_rounds = 0;
        self.empty_flat_rounds = 0;
        self.empty_prev_cum_min_us = 0;
        self.empty_no_drop_rounds = 0;
        self.empty_first_round_min_us = 0;
        self.empty_sample_start_us = 0;
        self.empty_sample_until_us = 0;
        self.empty_stand_sum_us = 0;
        self.empty_stand_cnt = 0;
        self.cycle_dirty = true;
    }

    /// Packet serialization time using peak-anchored BW so `cwnd=4` starvation does not inflate `3*pkt_us`
    #[inline]
    fn ref_pkt_us(&self, mss: u32) -> u64 {
        let mut bw_ref = self.bw_ewma_bps;
        if self.peak_bdp_q10 > 0 && self.base_rtt_us > 0 && mss > 0 {
            let peak_bytes = (self.peak_bdp_q10 * u64::from(mss)) >> 10;
            let peak_bw = (peak_bytes * 1_000_000) / self.base_rtt_us;
            if peak_bw / 4 > bw_ref {
                bw_ref = peak_bw / 4;
            }
        }
        if bw_ref == 0 || mss == 0 {
            return 0;
        }
        (u64::from(mss) * 1_000_000) / bw_ref
    }

    fn finish_probe_empty(&mut self, now_us: u64) {
        let base = self.base_rtt_us;
        let win_min_us = self.win_rtt_min.get();
        let queue_growing = self.empty_stage == 2
            && self.saved_cwnd_q10 > (8 << 10)
            && base > 0
            && self.empty_min_rtt_us > base + (base / 10).max(5000)
            && self.empty_first_round_min_us > 0
            && self.empty_prev_round_min_us
                > self.empty_first_round_min_us
                    + (self.empty_first_round_min_us / 6).max(5000);
        let drained_ok = !queue_growing;
        let mut base_rose = false;
        let mut j_lifted = false;

        // Strict invariant: Stage 1 (0.90x) MUST NOT lift R0
        if drained_ok && self.empty_stage == 2 && base > 0 {
            let shift_thresh = ((base * 15) / 100).max(5000);
            let pkt_us = self.ref_pkt_us(self.last_mss);
            let rose_thresh = shift_thresh.max(3 * pkt_us);
            let flat_rose =
                self.empty_flat_rounds >= 2 && self.empty_min_rtt_us > base + rose_thresh;
            let win_expired_rose = self.empty_is_anomaly
                && win_min_us > base + rose_thresh
                && self.empty_min_rtt_us > base + rose_thresh;
            let stuck_thresh = (base / 4).max(10_000).max(3 * pkt_us);
            let stuck_rose = self.empty_no_drop_rounds >= 2
                && self.saved_cwnd_q10 <= (6 << 10)
                && self.empty_min_rtt_us > base + stuck_thresh;
            base_rose = flat_rose || win_expired_rose || stuck_rose;
            if base_rose {
                let lifted = if !flat_rose && !stuck_rose && win_expired_rose {
                    win_min_us.min(self.empty_min_rtt_us)
                } else {
                    self.empty_min_rtt_us
                };
                self.commit_base_rtt(now_us, lifted);
            }
        }

        let mut handover_unsettled = false;
        if !base_rose && self.empty_min_rtt_us > 0 && self.empty_min_rtt_us < base {
            self.base_rtt_us = self.empty_min_rtt_us;
        }
        if base_rose && self.empty_prev_round_min_us > self.base_rtt_us + 5000 {
            handover_unsettled = true;
            if !self.fixed_j() {
                self.jitter_us = 0;
                self.has_jitter = false;
                self.first_empty_done = false;
            }
        }

        if drained_ok && !handover_unsettled && !self.fixed_j() && self.empty_stand_cnt >= 2 {
            let cur_base = self.base_rtt_us;
            let old_j = self.jitter_us;
            let mean_stand = self.empty_stand_sum_us / u64::from(self.empty_stand_cnt);
            let pace_gap_us = if self.phase_pacing_bps > 0 && self.last_mss > 0 {
                ((u64::from(self.last_mss) * 1_000_000) / self.phase_pacing_bps).min(40_000)
            } else {
                0
            };
            let empty_floor_excess = self.empty_min_rtt_us.saturating_sub(cur_base);
            let delack_bias_us = pace_gap_us.min(empty_floor_excess);
            let raw_j = mean_stand.saturating_sub(cur_base);
            let measured_j = raw_j.saturating_sub(delack_bias_us).min(COPA_V4_MAX_JITTER_US);

            if !self.has_jitter || !self.first_empty_done {
                self.jitter_us = measured_j;
            } else if self.empty_is_anomaly {
                self.jitter_us = if measured_j > self.jitter_us + 1500 {
                    measured_j
                } else {
                    (self.jitter_us + 3 * measured_j) / 4
                };
            } else if measured_j <= 500 && self.jitter_us >= 1500 {
                self.jitter_us = measured_j;
            } else if self.empty_stage == 1 && measured_j < self.jitter_us {
                self.jitter_us = (3 * self.jitter_us + measured_j) / 4;
            } else {
                self.jitter_us = (self.jitter_us + measured_j) / 2;
            }

            if self.jitter_us > old_j + 1500 {
                j_lifted = true;
            }
            self.has_jitter = true;
            self.low_j_streak = 0;
            self.low_j_sum_us = 0;
        }

        if j_lifted || base_rose {
            self.anomaly_fail_streak = 0;
        } else if !base_rose && self.empty_is_anomaly && self.anomaly_fail_streak < 4 {
            self.anomaly_fail_streak += 1;
        }

        if self.fixed_j() || self.has_jitter {
            self.first_empty_done = true;
        }

        // Restore cwnd smoothly (capped near pre-drain BDP); NEVER touch delta here
        let mut restore_q10 = self.saved_cwnd_q10;
        let ref_bw = self.saved_bw_bps.max(self.bw_ewma_bps);
        if ref_bw > 0 && self.last_mss > 0 && self.base_rtt_us > 0 {
            let target_rtt = self.base_rtt_us + self.dq_target_us.max(self.jitter_us + 2000);
            let bdp_bytes = ((u128::from(ref_bw) * u128::from(target_rtt)) / 1_000_000) as u64;
            let bdp_q10 = (bdp_bytes << 10) / u64::from(self.last_mss);
            let cap_q10 = (bdp_q10 * 105) / 100 + (2 << 10);
            if cap_q10 < restore_q10 {
                restore_q10 = cap_q10;
            }
        }
        self.cwnd_q10 = restore_q10.max(u64::from(COPA_V4_MIN_CWND_PKTS) << 10);

        self.phase = CopaAutoV4Phase::Cruise;
        self.empty_stage = 0;
        self.phase_pacing_bps = 0;
        self.last_nearly_empty_us = now_us;
        self.rate_suppress_until_us = now_us + (2 * self.srtt_us).max(40_000);
        self.reset_dispersion();
        self.reset_velocity();
        self.reset_cycle(now_us);
    }

    /// Module 3: Outer-loop update (every 4 steady RTTs in CRUISE).
    /// Consumes `(R0, j, k)` -> closed-form target `d_{q,theta}*` -> Prop. 9 AIMD on `1/delta`.
    fn outer_update(&mut self, mss: u32) {
        let base_rtt = self.base_rtt_us;
        if self.cycle_acks == 0 || base_rtt == 0 {
            return;
        }
        let mut j = self.jitter_us;
        let cycle_dq_us = self.cycle_dq_sum_us / self.cycle_acks;

        // Downward-j invariant: 4 consecutive cycles well below j -> adjust j down
        if !self.fixed_j() && self.has_jitter && self.jitter_us > 0 {
            if cycle_dq_us * 100 < self.jitter_us * 70 {
                self.low_j_sum_us += cycle_dq_us;
                self.low_j_streak += 1;
                if self.low_j_streak >= 4 {
                    let mean_low = self.low_j_sum_us / u64::from(self.low_j_streak);
                    self.jitter_us = (self.jitter_us + mean_low) / 2;
                    j = self.jitter_us;
                    self.low_j_streak = 0;
                    self.low_j_sum_us = 0;
                }
            } else {
                self.low_j_streak = 0;
                self.low_j_sum_us = 0;
            }
        }

        let cycle_w_us = cycle_dq_us.saturating_sub(j);
        let pkt_us = if self.bw_ewma_bps > 0 && mss > 0 {
            (u64::from(mss) * 1_000_000) / self.bw_ewma_bps
        } else {
            0
        };
        let dd1_floor = (2 * pkt_us).max(500);

        if let Some(mut k_sample_us) = self.compute_dispersion_k() {
            if pkt_us > 0 && k_sample_us > 0 {
                let q_est = int_sqrt64(k_sample_us.saturating_mul(base_rtt + j));
                if q_est <= 2 * pkt_us {
                    k_sample_us = 0;
                }
            }
            self.smooth_k(k_sample_us);
        }

        // Closed-form target + Prop. 5 observable floor on jittery links
        let w_opt = if self.has_k && self.k_us > 0 {
            copa_target_dq_us(0, self.k_us, base_rtt + j, self.cfg.theta_milli)
        } else {
            0
        };
        let w_floor = if j >= 1000 { (j / 4).max(1500) } else { 0 };
        let target_us = j + w_opt.max(w_floor);
        self.dq_target_us = target_us;

        // Clean D/D/1 wired link: return delta gently toward 0.50
        if j < 1000 && target_us <= j + dd1_floor && (target_us == 0 || cycle_dq_us <= j + dd1_floor)
        {
            let cur = if self.delta_run_q20 > 0 {
                self.delta_run_q20
            } else {
                self.delta_q20
            };
            let next = ((cur * 5) / 4).min(COPA_V4_DELTA_MAX_Q20);
            self.delta_run_q20 = next;
            self.delta_q20 = next;
            return;
        }

        // Prop. 6 dual-regime AIMD outer loop on 1/delta
        if target_us > 0 {
            let eff_dq = cycle_dq_us.max(10);
            let cur_d = if self.delta_run_q20 > 0 {
                self.delta_run_q20
            } else {
                self.delta_q20
            };
            let next_d = if eff_dq >= target_us {
                let err_q16 = copa_ln_ratio_q16(eff_dq, target_us).clamp(0, COPA_V4_MAX_STEP_Q16);
                let mult_q16 = copa_exp_q16(err_q16 >> 2);
                let nd = ((u128::from(cur_d) * u128::from(mult_q16)) >> COPA_Q16_SHIFT) as u64;
                (nd.min(u64::from(COPA_V4_DELTA_MAX_Q20)) as u32)
                    .clamp(COPA_V4_DELTA_MIN_Q20, COPA_V4_DELTA_MAX_Q20)
            } else {
                let err_q16 = copa_ln_ratio_q16(target_us, eff_dq).clamp(0, COPA_V4_MAX_STEP_Q16);
                let inv_cur_q16 = (1u64 << 36) / u64::from(cur_d.max(1));
                let inv_cap_q16 = (inv_cur_q16 * 3) / 2;
                let mut inv_next_q16 = if j >= 1000 && cycle_w_us <= pkt_us.max(500) {
                    inv_cap_q16
                } else {
                    inv_cur_q16 + 10 * (err_q16 as u64)
                };
                if inv_next_q16 > inv_cap_q16 {
                    inv_next_q16 = inv_cap_q16;
                }
                let nd = ((1u64 << 36) / inv_next_q16.max(1)) as u32;
                nd.clamp(COPA_V4_DELTA_MIN_Q20, COPA_V4_DELTA_MAX_Q20)
            };
            self.delta_run_q20 = next_d;
            self.delta_q20 = next_d;
        }
    }

    /// Optional delay-only competitive mode check (TCPCOOP; zero loss triggers)
    fn update_mode(&mut self, now_us: u64, recent_min_us: u64) {
        if !self.cfg.mode_switching {
            return;
        }
        let rtt_max_us = self.rtt_max.get();
        let base = self.base_rtt_us;
        let span_us = rtt_max_us.saturating_sub(base);
        let dq_us = self.dq_us;
        let shift_thresh = ((base * 15) / 100).max(5000);
        let floor_shifted = base > 0
            && recent_min_us > base + shift_thresh.max(10_000)
            && (self.last_anomaly_probe_us == 0 || now_us >= self.last_anomaly_probe_us + 4_000_000);

        if self.phase == CopaAutoV4Phase::ProbeEmpty || floor_shifted {
            self.last_nearly_empty_us = now_us;
            return;
        }

        let mut nearly_empty = if self.has_jitter && self.jitter_us < 15_000 {
            let eff_dq = dq_us.saturating_sub(self.jitter_us);
            let eff_span = span_us.saturating_sub(self.jitter_us);
            eff_dq <= 1000 || eff_dq <= eff_span / 2 + 100
        } else {
            dq_us == 0 || dq_us <= span_us / 2 + 100
        };
        if !self.competitive {
            let quiet_ceil = (2 * self.dq_target_us).max(self.jitter_us + 15_000);
            if self.last_ack_app_limited || dq_us <= quiet_ceil {
                nearly_empty = true;
            }
        }

        if nearly_empty {
            self.last_nearly_empty_us = now_us;
        }

        let want_comp =
            now_us > self.last_nearly_empty_us && (now_us - self.last_nearly_empty_us) > 10 * self.srtt_us;
        if want_comp != self.competitive {
            self.competitive = want_comp;
            if want_comp {
                self.phase = CopaAutoV4Phase::Cruise;
                self.empty_stage = 0;
                self.phase_pacing_bps = 0;
                self.delta_q20 = self.delta_q20.clamp(20_972, COPA_V4_DELTA_MAX_Q20);
                self.last_comp_backoff_us = 0;
            } else {
                self.delta_q20 = if self.delta_run_q20 > 0 {
                    self.delta_run_q20
                } else {
                    self.cfg.init_delta_q20
                };
            }
        }
    }

    /// Main per-ACK congestion control step.
    /// Returns updated congestion window in packets.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn on_ack(
        &mut self,
        board: Option<&ProbeBoard>,
        now_us: u64,
        rtt_sample_us: u64,
        mut srtt_us: u64,
        acked_pkts: u32,
        mss: u32,
        rate_bps: u64,
        app_limited: bool,
        low_flight: bool,
    ) -> u32 {
        let prev_time = self.last_time_us;
        if now_us > self.last_time_us {
            self.last_time_us = now_us;
        }
        if mss > 0 {
            self.last_mss = mss;
        }
        if rtt_sample_us == 0 {
            return (self.cwnd_q10 >> 10) as u32;
        }
        if srtt_us == 0 {
            srtt_us = rtt_sample_us;
        }
        self.srtt_us = srtt_us;
        let srtt_eff = srtt_us.max(10_000);

        // Track base RTT R0 (immediate downward update)
        if self.base_rtt_us == 0 || rtt_sample_us < self.base_rtt_us {
            if self.base_rtt_us > 0 && rtt_sample_us + 3000 < self.base_rtt_us {
                self.last_anomaly_probe_us = 0;
            }
            self.base_rtt_us = rtt_sample_us;
        }

        // Application-idle pause handling
        if prev_time > 0 && now_us > prev_time && (now_us - prev_time) >= (4 * srtt_eff).max(300_000)
        {
            let gap_us = now_us - prev_time;
            self.phase = CopaAutoV4Phase::Cruise;
            self.empty_stage = 0;
            self.phase_pacing_bps = 0;
            self.loaded_since_us = 0;
            self.competitive = false;
            self.last_nearly_empty_us = now_us;
            self.reset_dispersion();
            if self.last_ack_app_limited {
                let mut decayed = self.peak_bdp_q10;
                if gap_us > 1_000_000 {
                    decayed = (decayed * 7) / 10;
                }
                if gap_us > 2_000_000 {
                    decayed = (decayed * 7) / 10;
                }
                self.peak_bdp_q10 = decayed;
                if decayed / 2 > self.cwnd_q10 {
                    self.cwnd_q10 = (decayed / 2)
                        .max(10 << 10)
                        .min(u64::from(COPA_V4_MAX_CWND_PKTS) << 10);
                }
                if decayed == 0 || self.cwnd_q10 < (decayed * 3) / 4 {
                    self.slow_start = true;
                    self.ss_confirm_since_us = 0;
                    self.ss_high_dq_acks = 0;
                    self.ss_high_dq_since_us = 0;
                }
                self.reset_velocity();
            }
            self.reset_cycle(now_us);
        }

        // Track loaded intervals vs app-limited intervals
        if srtt_us > 4 * rtt_sample_us
            || (self.last_loaded_ack_us > 0
                && now_us > self.last_loaded_ack_us + (2 * srtt_eff).max(50_000))
        {
            self.loaded_since_us = 0;
        }
        if !app_limited && srtt_us <= 4 * rtt_sample_us {
            self.last_loaded_ack_us = now_us;
            if self.loaded_since_us == 0 {
                self.loaded_since_us = now_us;
            }
        }
        self.last_ack_app_limited = app_limited;

        // Passive empty-pipe observer (merges RPC/low-flight and post-idle checks)
        let obs_low = low_flight
            && self.phase == CopaAutoV4Phase::Cruise
            && !self.competitive
            && srtt_us <= 4 * rtt_sample_us;
        self.observe_empty(now_us, rtt_sample_us, obs_low);

        // Update RTT filters
        let win_rtt_min_us =
            self.win_rtt_min
                .update_min(COPA_V4_MIN_RTT_WIN_US, now_us, rtt_sample_us);
        let recent_min_us = self.recent_rtt_min.update_min(
            (8 * srtt_eff).clamp(600_000, 2_000_000),
            now_us,
            rtt_sample_us,
        );
        let standing_us =
            self.rtt_standing
                .update_min((srtt_us / 2).max(1000), now_us, rtt_sample_us);
        self.rtt_max
            .update_max((4 * srtt_us).max(40_000), now_us, rtt_sample_us);
        self.standing_us = standing_us;
        let dq_us = standing_us.saturating_sub(self.base_rtt_us);
        self.dq_us = dq_us;

        // Delivery-rate tracking
        if rate_bps > 0 {
            if !app_limited || rate_bps > self.recent_deliv_bps {
                self.recent_deliv_bps = if self.recent_deliv_bps > 0 {
                    (self.recent_deliv_bps + rate_bps) / 2
                } else {
                    rate_bps
                };
            }
            if !app_limited || rate_bps > self.bw_ewma_bps {
                self.bw_ewma_bps = if self.bw_ewma_bps > 0 {
                    (7 * self.bw_ewma_bps + rate_bps) / 8
                } else {
                    rate_bps
                };
                if mss > 0 {
                    let bdp_bytes =
                        ((u128::from(self.bw_ewma_bps) * u128::from(self.base_rtt_us)) / 1_000_000)
                            as u64;
                    let bdp_q10 = (bdp_bytes << 10) / u64::from(mss);
                    if bdp_q10 > self.peak_bdp_q10 {
                        self.peak_bdp_q10 = bdp_q10;
                    }
                }
            }
        }

        // Optional delay-only competitive mode
        self.update_mode(now_us, recent_min_us);

        // ==================== PHASE: PROBE_EMPTY (two-stage) ====================
        if self.phase == CopaAutoV4Phase::ProbeEmpty {
            let elapsed = now_us.saturating_sub(self.phase_start_us);
            let base = self.base_rtt_us;
            let mut finished = false;

            if !app_limited
                && rate_bps > 0
                && elapsed >= srtt_eff / 2
                && self.recent_deliv_bps > 0
                && self.recent_deliv_bps < (self.phase_pacing_bps * 85) / 100
                && self.recent_deliv_bps < self.empty_ref_bw_bps
            {
                let min_rate =
                    (u64::from(COPA_V4_MIN_CWND_PKTS) * u64::from(mss) * 1_000_000) / srtt_eff;
                let pct = if self.empty_stage == 2 { 75 } else { 90 };
                self.empty_ref_bw_bps = self.recent_deliv_bps;
                self.phase_pacing_bps = ((self.empty_ref_bw_bps * pct) / 100).max(min_rate);
            }

            if self.empty_min_rtt_us == 0 || rtt_sample_us < self.empty_min_rtt_us {
                self.empty_min_rtt_us = rtt_sample_us;
            }
            if self.empty_round_min_us == 0 || rtt_sample_us < self.empty_round_min_us {
                self.empty_round_min_us = rtt_sample_us;
            }

            if now_us >= self.empty_round_start_us + srtt_eff {
                if self.empty_round_min_us > 0 {
                    self.empty_rounds += 1;
                    if self.empty_first_round_min_us == 0 {
                        self.empty_first_round_min_us = self.empty_round_min_us;
                    }
                    if self.empty_prev_cum_min_us > 0 {
                        let ctol = (self.empty_min_rtt_us / 40).max(1000);
                        if self.empty_min_rtt_us + ctol >= self.empty_prev_cum_min_us {
                            self.empty_no_drop_rounds += 1;
                        } else {
                            self.empty_no_drop_rounds = 0;
                        }
                    }
                    self.empty_prev_cum_min_us = self.empty_min_rtt_us;

                    if self.empty_stage == 2 && self.empty_prev_round_min_us > 0 {
                        let diff = self
                            .empty_prev_round_min_us
                            .abs_diff(self.empty_round_min_us);
                        let tol = (self.empty_round_min_us / 25).max(1500);
                        if diff <= tol {
                            self.empty_flat_rounds += 1;
                        } else {
                            self.empty_flat_rounds = 0;
                        }
                    }

                    if self.empty_stage == 1
                        && self.empty_rounds == 2
                        && self.empty_prev_round_min_us > 0
                    {
                        let tau_drop = (base / 20).max(1000);
                        let tau_base = (base / 20).max(1500);
                        let no_drop =
                            self.empty_prev_round_min_us <= self.empty_round_min_us + tau_drop;
                        let at_base = standing_us <= base + self.jitter_us + tau_base;

                        if no_drop && at_base {
                            if self.fixed_j() {
                                self.finish_probe_empty(now_us);
                                finished = true;
                            } else {
                                let slen = (3 * srtt_eff).clamp(100_000, 250_000);
                                self.empty_sample_start_us = now_us;
                                self.empty_sample_until_us = now_us + slen;
                                self.phase_deadline_us =
                                    self.phase_deadline_us.max(self.empty_sample_until_us);
                            }
                        } else {
                            // Escalate Stage 1 (0.90x) -> Stage 2 (0.75x drain)
                            let min_rate =
                                (u64::from(COPA_V4_MIN_CWND_PKTS) * u64::from(mss) * 1_000_000)
                                    / srtt_eff;
                            let ext = (4 * srtt_eff).clamp(250_000, 700_000);
                            self.empty_stage = 2;
                            self.phase_pacing_bps =
                                ((self.empty_ref_bw_bps * 75) / 100).max(min_rate);
                            self.phase_deadline_us = self.phase_deadline_us.max(now_us + ext);
                            self.empty_flat_rounds = 0;
                            self.empty_no_drop_rounds = 0;
                            self.empty_first_round_min_us = 0;
                            self.empty_sample_start_us = 0;
                            self.empty_sample_until_us = 0;
                        }
                    }

                    self.empty_prev_round_min_us = self.empty_round_min_us;
                    self.empty_round_min_us = 0;
                }
                self.empty_round_start_us = now_us;
            }

            if !finished
                && self.empty_stage == 2
                && self.empty_sample_start_us == 0
                && elapsed >= srtt_eff.max(25_000)
            {
                let tol = (base / 20).max(1000);
                let samp_len = (4 * srtt_eff).clamp(120_000, 300_000);
                let tail_guard = (2 * srtt_eff).clamp(80_000, 200_000);
                let back = standing_us <= base + self.jitter_us + tol;
                let hit_r0 = elapsed >= 2 * srtt_eff
                    && self.empty_min_rtt_us > 0
                    && self.empty_min_rtt_us <= base + tol
                    && self.empty_no_drop_rounds >= 1;
                let plat = elapsed >= 2 * srtt_eff
                    && (self.empty_flat_rounds >= 2 || self.empty_no_drop_rounds >= 2);
                let near_deadline = now_us + tail_guard >= self.phase_deadline_us
                    && (self.empty_prev_round_min_us == 0
                        || self.empty_round_min_us == 0
                        || self.empty_round_min_us + tol >= self.empty_prev_round_min_us);
                if back || hit_r0 || plat || near_deadline {
                    self.empty_sample_start_us = now_us;
                    self.empty_sample_until_us = (now_us + samp_len).min(self.phase_deadline_us);
                }
            }

            if !finished && self.empty_sample_start_us > 0 {
                self.empty_stand_sum_us += standing_us;
                self.empty_stand_cnt += 1;
            }

            if !finished {
                if now_us >= self.phase_deadline_us
                    || (self.empty_sample_until_us > 0 && now_us >= self.empty_sample_until_us)
                {
                    self.finish_probe_empty(now_us);
                } else {
                    if self.empty_stage == 2 {
                        let target_q10 = ((self.saved_cwnd_q10 * 70) / 100)
                            .max(u64::from(COPA_V4_MIN_CWND_PKTS) << 10);
                        let frac = ((elapsed * 1024) / srtt_eff).min(1024);
                        self.cwnd_q10 = ((self.saved_cwnd_q10 * (1024 - frac))
                            + (target_q10 * frac))
                            >> 10;
                        self.cwnd_q10 = self
                            .cwnd_q10
                            .max(u64::from(COPA_V4_MIN_CWND_PKTS) << 10);
                    }
                    return (self.cwnd_q10 >> 10) as u32;
                }
            }
        }

        // Track 4-s sliding max cwnd for unified anomaly trigger
        self.recent_cwnd_max
            .update_max(4_000_000, now_us, self.cwnd_q10);

        // (T3) Unified anomaly trigger: floor-shifted R0 OR shrunk-cwnd with elevated dq
        if !low_flight && !self.slow_start && self.base_rtt_us > 0 {
            let shift_thresh = ((self.base_rtt_us * 15) / 100).max(5000);
            let ho_pkt_us = self.ref_pkt_us(mss);
            let ho_thresh = shift_thresh.max(8000).max(3 * ho_pkt_us);
            let at_min_cwnd = self.cwnd_q10 <= ((u64::from(COPA_V4_MIN_CWND_PKTS) + 1) << 10);
            let floor_shifted = recent_min_us > self.base_rtt_us + ho_thresh
                || (at_min_cwnd
                    && 4 * ho_pkt_us < self.base_rtt_us
                    && standing_us > self.base_rtt_us + self.jitter_us + ho_thresh);
            let mut j_jump_triggered = false;
            let gap = 4_000_000u64 << self.anomaly_fail_streak.min(3);

            if floor_shifted {
                if self.base_shift_since_us == 0 {
                    self.base_shift_since_us = now_us;
                }
                if now_us >= self.base_shift_since_us + 2 * srtt_eff
                    && (self.last_anomaly_probe_us == 0
                        || now_us >= self.last_anomaly_probe_us + gap)
                {
                    self.last_anomaly_probe_us = now_us;
                    self.base_shift_since_us = 0;
                    self.competitive = false;
                    self.start_probe_empty(now_us, mss, false, true);
                    return (self.cwnd_q10 >> 10) as u32;
                }
            } else {
                self.base_shift_since_us = 0;
                if recent_min_us <= self.base_rtt_us + shift_thresh {
                    self.anomaly_fail_streak = 0;
                }
            }

            if !self.fixed_j() && self.first_empty_done {
                let rmax_cwnd = self.recent_cwnd_max.get();
                let starved_cwnd = self.cwnd_q10 <= (10 << 10)
                    && self.peak_bdp_q10 >= (20 << 10)
                    && self.delta_q20 >= COPA_V4_DELTA_MAX_Q20 / 2;
                let shrunk = (rmax_cwnd >= (25 << 10)
                    && self.cwnd_q10 * 100 < rmax_cwnd * 50
                    && self.cwnd_q10 <= (20 << 10))
                    || starved_cwnd;
                if shrunk {
                    if self.j_jump_round_start_us == 0 {
                        self.j_jump_round_start_us = now_us;
                    }
                    self.j_jump_dq_sum_us += dq_us;
                    self.j_jump_dq_cnt += 1;
                    if now_us >= self.j_jump_round_start_us + srtt_eff && self.j_jump_dq_cnt > 0 {
                        let mean_dq = self.j_jump_dq_sum_us / u64::from(self.j_jump_dq_cnt);
                        self.j_jump_round_start_us = now_us;
                        self.j_jump_dq_sum_us = 0;
                        self.j_jump_dq_cnt = 0;
                        let thresh = self
                            .dq_target_us
                            .max(self.jitter_us + (self.jitter_us / 2).max(2500));
                        if mean_dq > thresh {
                            self.j_jump_rounds += 1;
                            if self.j_jump_rounds >= 2
                                && (self.last_anomaly_probe_us == 0
                                    || now_us >= self.last_anomaly_probe_us + gap)
                            {
                                self.last_anomaly_probe_us = now_us;
                                self.j_jump_rounds = 0;
                                self.j_jump_round_start_us = 0;
                                self.competitive = false;
                                j_jump_triggered = true;
                            }
                        } else {
                            self.j_jump_rounds = 0;
                        }
                    }
                } else {
                    self.j_jump_rounds = 0;
                    self.j_jump_round_start_us = 0;
                    self.j_jump_dq_sum_us = 0;
                    self.j_jump_dq_cnt = 0;
                }
            }
            if j_jump_triggered {
                self.start_probe_empty(now_us, mss, false, true);
                return (self.cwnd_q10 >> 10) as u32;
            }
        }

        // ==================== PHASE: CRUISE ====================
        if !self.competitive {
            if self.delta_run_q20 > 0 {
                self.delta_q20 = self.delta_run_q20;
            }

            // (T1) Initial & (T2) 15-s aligned PROBE_EMPTY
            if !app_limited
                && self.loaded_since_us > 0
                && !self.slow_start
                && now_us >= self.loaded_since_us + (3 * srtt_us).max(200_000)
            {
                let severe_backlog = dq_us > (self.base_rtt_us * 2).max(50_000);
                if !self.fixed_j() && !self.first_empty_done && !severe_backlog {
                    self.start_probe_empty(now_us, mss, false, false);
                    return (self.cwnd_q10 >> 10) as u32;
                }
                if self.first_empty_done && !severe_backlog {
                    let slot = now_us / COPA_V4_EMPTY_PERIOD_US;
                    let phase_us = now_us - slot * COPA_V4_EMPTY_PERIOD_US;
                    let fresh_slot = !self.has_empty_slot || self.last_empty_slot != slot;
                    let board_req = board.is_some_and(|b| b.is_requested(slot));
                    let passive_recent =
                        self.passive_j_at_us > 0 && now_us < self.passive_j_at_us + 10_000_000;
                    let need_refresh = !self.fixed_j()
                        || win_rtt_min_us > self.base_rtt_us + (self.base_rtt_us / 40).max(1500);
                    if slot > 0
                        && fresh_slot
                        && phase_us < 500_000
                        && (board_req || (!passive_recent && need_refresh))
                    {
                        self.has_empty_slot = true;
                        self.last_empty_slot = slot;
                        if let Some(b) = board {
                            b.request(slot);
                        }
                        self.start_probe_empty(now_us, mss, true, false);
                        return (self.cwnd_q10 >> 10) as u32;
                    }
                }
            }

            // Feed RTT-anchored delivery-rate dispersion bins during steady cruise
            if !self.slow_start && self.base_rtt_us > 0 && now_us >= self.rate_suppress_until_us {
                let dt_nom = self.base_rtt_us.clamp(25_000, 200_000);
                if app_limited || self.velocity >= 4 {
                    self.rate_bin_dirty = true;
                }
                if self.rate_bin_start_us != 0 && dq_us < self.rate_bin_min_dq_us {
                    self.rate_bin_min_dq_us = dq_us;
                }
                if self.rate_bin_min_cwnd_q10 == 0 || self.cwnd_q10 < self.rate_bin_min_cwnd_q10 {
                    self.rate_bin_min_cwnd_q10 = self.cwnd_q10;
                }
                if self.cwnd_q10 > self.rate_bin_max_cwnd_q10 {
                    self.rate_bin_max_cwnd_q10 = self.cwnd_q10;
                }
                self.rate_bin_bytes += u64::from(acked_pkts) * u64::from(mss);
                if self.rate_bin_start_us == 0 {
                    self.rate_bin_start_us = now_us;
                    self.rate_bin_bytes = 0;
                    self.rate_bin_dirty = app_limited || self.velocity >= 4;
                    self.rate_bin_min_dq_us = dq_us;
                    self.rate_bin_min_cwnd_q10 = self.cwnd_q10;
                    self.rate_bin_max_cwnd_q10 = self.cwnd_q10;
                } else if now_us >= self.rate_bin_start_us + dt_nom {
                    let dt = now_us - self.rate_bin_start_us;
                    if self.rate_bin_bytes > 0 && dt > 0 {
                        let r_bps =
                            ((u128::from(self.rate_bin_bytes) * 1_000_000) / u128::from(dt)) as u64;
                        let ref_rate = if self.rate_cnt > 0 {
                            self.rate_ring[(self.rate_head + COPA_V4_RATE_RING_SZ - 1)
                                % COPA_V4_RATE_RING_SZ]
                        } else {
                            self.bw_ewma_bps
                        };
                        let sender_starved = self.rate_bin_min_dq_us <= self.jitter_us + 1000
                            && ref_rate > 0
                            && r_bps * 100 < ref_rate * 90;
                        let cwnd_swing = self.rate_bin_min_cwnd_q10 > 0
                            && self.rate_bin_max_cwnd_q10 * 100
                                > self.rate_bin_min_cwnd_q10 * 120;
                        if !self.rate_bin_dirty
                            && !sender_starved
                            && !cwnd_swing
                            && dt <= 2 * dt_nom
                        {
                            self.push_rate_bin(r_bps, dt);
                        }
                    }
                    self.rate_bin_start_us = now_us;
                    self.rate_bin_bytes = 0;
                    self.rate_bin_dirty = app_limited || self.velocity >= 4;
                    self.rate_bin_min_dq_us = dq_us;
                    self.rate_bin_min_cwnd_q10 = self.cwnd_q10;
                    self.rate_bin_max_cwnd_q10 = self.cwnd_q10;
                }
            }

            // Outer-loop 4-RTT cruise sampling
            if !low_flight
                && !self.slow_start
                && self.first_empty_done
                && (!app_limited || dq_us > self.dq_target_us.max(self.jitter_us + 5000))
            {
                if self.cycle_rounds >= 1 && !self.cycle_dirty {
                    self.cycle_dq_sum_us += dq_us;
                    self.cycle_acks += 1;
                }
                if now_us >= self.cycle_round_start_us + srtt_eff {
                    self.cycle_round_start_us = now_us;
                    self.cycle_rounds += 1;
                    if self.cycle_rounds >= 4 {
                        if !self.cycle_dirty && self.cycle_acks >= 4 {
                            self.outer_update(mss);
                        }
                        self.reset_cycle(now_us);
                    }
                }
            }
        } else {
            // Competitive mode (TCPCOOP): additive 1/delta increase per RTT, capped by 3*R0 guard
            let bloat_ceil = (3 * self.base_rtt_us).max(90_000);
            if self.delta_q20 < 52_429 && dq_us > bloat_ceil {
                if dq_us > (bloat_ceil * 3) / 2 {
                    self.delta_q20 = ((self.delta_q20 * 105) / 100).min(52_429);
                }
            } else {
                let inv_q10 = (1u64 << 30) / u64::from(self.delta_q20.max(1));
                let add_q10 = (u64::from(acked_pkts) << 20) / self.cwnd_q10.max(1024);
                self.delta_q20 = (((1u64 << 30) / (inv_q10 + add_q10).max(1)) as u32)
                    .max(COPA_V4_DELTA_MIN_Q20);
            }
        }

        // ==================== Module 4: Pure Copa Inner Loop ====================
        let increase = if dq_us == 0 {
            true
        } else {
            let denom = u128::from(self.delta_q20) * u128::from(dq_us);
            let target_q10 = if denom > 0 {
                ((u128::from(standing_us) << 30) / denom) as u64
            } else {
                u64::from(COPA_V4_MAX_CWND_PKTS) << 10
            };
            target_q10 >= self.cwnd_q10
        };

        if app_limited {
            if increase || low_flight {
                return (self.cwnd_q10 >> 10) as u32;
            }
            let app_ok = if self.dq_target_us > 0 {
                self.dq_target_us.max(self.jitter_us + 2000)
            } else {
                (self.jitter_us + 2000).max((self.base_rtt_us / 6).min(10_000))
            };
            if dq_us <= app_ok {
                return (self.cwnd_q10 >> 10) as u32;
            }
        }

        // Velocity update (once per SRTT)
        if !(increase && self.slow_start) {
            if self.last_rec_time_us == 0 {
                self.last_rec_time_us = now_us;
                self.last_rec_cwnd_q10 = self.cwnd_q10;
            } else if now_us >= self.last_rec_time_us + srtt_us {
                let dir = if self.cwnd_q10 > self.last_rec_cwnd_q10 {
                    Direction::Up
                } else {
                    Direction::Down
                };
                if dir != self.direction {
                    self.velocity = 1;
                    self.same_direction = 0;
                } else {
                    let mut thresh = 3;
                    self.same_direction += 1;
                    if self.dq_target_us > 0 && dir == Direction::Up && dq_us * 2 < self.dq_target_us
                    {
                        thresh = 1;
                    }
                    if self.same_direction >= thresh && self.velocity < (1 << 20) {
                        self.velocity <<= 1;
                    }
                }
                let cap = ((u128::from(self.delta_q20) * u128::from(self.cwnd_q10)) >> 30) as u64;
                while self.velocity > 1 && u64::from(self.velocity) > cap {
                    self.velocity >>= 1;
                }
                self.direction = dir;
                self.last_rec_time_us = now_us;
                self.last_rec_cwnd_q10 = self.cwnd_q10;
            }
        }

        if increase {
            self.ss_confirm_since_us = 0;
            self.ss_high_dq_acks = 0;
            self.ss_high_dq_since_us = 0;
            self.dec_round_start_us = 0;
            if self.slow_start {
                self.cwnd_q10 += u64::from(acked_pkts) << 10;
            } else {
                let num = u128::from(acked_pkts) * u128::from(self.velocity);
                let denom = ((u128::from(self.delta_q20) * u128::from(self.cwnd_q10)) >> 20).max(1);
                self.cwnd_q10 += ((num << 20) / denom) as u64;
            }
        } else {
            if self.slow_start {
                let jguard = (self.jitter_us + 4000).max((self.base_rtt_us / 4).min(10_000));
                if dq_us < jguard {
                    self.ss_high_dq_acks = 0;
                    self.ss_high_dq_since_us = 0;
                    if self.ss_confirm_since_us == 0 {
                        self.ss_confirm_since_us = now_us;
                    }
                    if now_us < self.ss_confirm_since_us + srtt_us.max(20_000) {
                        return (self.cwnd_q10 >> 10) as u32;
                    }
                } else {
                    if self.ss_high_dq_since_us == 0 {
                        self.ss_high_dq_since_us = now_us;
                    }
                    self.ss_high_dq_acks += 1;
                    if self.ss_high_dq_acks < 2
                        || now_us < self.ss_high_dq_since_us + (srtt_us / 4).min(25_000)
                    {
                        return (self.cwnd_q10 >> 10) as u32;
                    }
                }
                self.ss_confirm_since_us = 0;
                self.ss_high_dq_acks = 0;
                self.ss_high_dq_since_us = 0;
            }
            self.slow_start = false;
            let num = u128::from(acked_pkts) * u128::from(self.velocity);
            let denom = ((u128::from(self.delta_q20) * u128::from(self.cwnd_q10)) >> 20).max(1);
            let step_q10 = ((num << 20) / denom) as u64;

            if self.dec_round_start_us == 0 || now_us >= self.dec_round_start_us + srtt_eff {
                self.dec_round_start_us = now_us;
                self.dec_round_floor_q10 =
                    (self.cwnd_q10 >> 1).max(u64::from(COPA_V4_MIN_CWND_PKTS) << 10);
            }
            if self.cwnd_q10 > step_q10 {
                self.cwnd_q10 -= step_q10;
            } else {
                self.cwnd_q10 = u64::from(COPA_V4_MIN_CWND_PKTS) << 10;
            }
            if self.cwnd_q10 < self.dec_round_floor_q10 {
                self.cwnd_q10 = self.dec_round_floor_q10;
            }
        }

        self.cwnd_q10 = self.cwnd_q10.clamp(
            u64::from(COPA_V4_MIN_CWND_PKTS) << 10,
            u64::from(COPA_V4_MAX_CWND_PKTS) << 10,
        );
        (self.cwnd_q10 >> 10) as u32
    }
}
