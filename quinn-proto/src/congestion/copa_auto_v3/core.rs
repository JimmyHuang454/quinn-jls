//! Copa-Auto v3 core congestion control state machine.
//!
//! Ported faithfully from `copa_auto_v3.h` in `copa-delta-repro`.

use std::sync::atomic::{AtomicU64, Ordering};

use super::math::{
    COPA_LN2_Q16, COPA_Q16_SHIFT, copa_exp_q16, copa_ln_ratio_q16, copa_target_dq_us, int_sqrt64,
};

pub(super) const COPA_V3_MIN_CWND_PKTS: u32 = 4;
pub(super) const COPA_V3_MAX_CWND_PKTS: u32 = 1_000_000;
pub(super) const COPA_V3_MAX_JITTER_US: u64 = 20_000;
pub(super) const COPA_V3_MIN_RTT_WIN_US: u64 = 10_000_000;
pub(super) const COPA_V3_EMPTY_PERIOD_US: u64 = 15_000_000;
pub(super) const COPA_V3_DELTA_MIN_Q20: u32 = 1049;
pub(super) const COPA_V3_DELTA_MAX_Q20: u32 = 524_288;
pub(super) const COPA_V3_DELTA_INIT_Q20: u32 = 524_288;
const COPA_V3_MAX_STEP_Q16: i64 = 2 * COPA_LN2_Q16;

const COPA_V3_MU_RING_SZ: usize = 6;
const COPA_V3_PROBE_MIN_GAP_US: u64 = 1_500_000;
const COPA_V3_PROBE_MAX_GAP_US: u64 = 3_000_000;

const COPA_V3_DIFF_BIN_US: u64 = 10_000;
const COPA_V3_DIFF_BIN_RING: usize = 32;
const COPA_V3_DIFF_SCALES: usize = 3;
const COPA_V3_DIFF_WIN: usize = 16;

/// Estimation variant used by `copa-auto-v3`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CopaAutoV3Variant {
    /// Scheme A: BBR-style gentle unbiased-mean `ProbeBW` (`c`, `k`)
    ProbeBw = 0,
    /// Scheme B: passive multi-scale Queue-Diffusion (`v_W` -> `k`, zero `ProbeBW`)
    Diffusion = 1,
    /// Two-regime fusion (`copa-auto-v3` default): Scheme B cruise + on-demand Scheme A ignition
    Hybrid = 2,
}

/// Active phase of the `copa-auto-v3` state machine
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CopaAutoV3Phase {
    /// Normal Copa cruise (outer-loop `d_{q,theta}*` and AIMD on `1/delta`)
    Cruise = 0,
    /// Shared drain/calibration phase measuring `R0`, `j`, and empty-queue jitter variance
    ProbeEmpty = 1,
    /// Scheme A 1-RTT `1.25x` bandwidth probe
    ProbeUp = 2,
    /// Scheme A 1-RTT `0.80x` drain and capacity observation
    ProbeDrain = 3,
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
pub(super) struct CopaV3Cfg {
    pub(super) variant: CopaAutoV3Variant,
    pub(super) mode_switching: bool,
    pub(super) jitter_us: i32,
    pub(super) theta_milli: u32,
    pub(super) init_delta_q20: u32,
}

#[derive(Debug, Clone, Copy, Default)]
struct DiffBin {
    idx: u64,
    min_raw_dq_us: u32,
}

#[derive(Debug, Clone)]
pub(super) struct CopaV3State {
    pub(super) cfg: CopaV3Cfg,

    // Core Copa state
    pub(super) cwnd_q10: u64,
    pub(super) delta_q20: u32,
    pub(super) delta_run_q20: u32,
    pub(super) velocity: u32,
    direction: Direction,
    same_direction: u32,
    last_rec_time_us: Option<u64>,
    last_rec_cwnd_q10: u64,
    pub(super) slow_start: bool,
    ss_confirm_since_us: Option<u64>,
    dec_round_start_us: Option<u64>,
    dec_round_floor_q10: u64,

    // RTT & queue tracking
    win_rtt_min: MinMax,
    recent_rtt_min: MinMax,
    rtt_standing: MinMax,
    rtt_max: MinMax,
    pub(super) base_rtt_us: u64,
    pub(super) standing_us: u64,
    pub(super) srtt_us: u64,
    pub(super) dq_us: u64,
    last_time_us: u64,
    loaded_since_us: Option<u64>,
    last_loaded_ack_us: Option<u64>,
    last_app_limited_us: Option<u64>,
    seen_app_limited: bool,
    last_ack_app_limited: bool,

    // Competitive mode (ONLY delay-triggered TCPCOOP; never MODE_LOSS)
    pub(super) competitive: bool,
    last_nearly_empty_us: u64,
    last_comp_backoff_us: Option<u64>,
    delta_before_comp_backoff: Option<u32>,

    // Estimated physical parameters (R0, j, k, rho, c, dq*)
    pub(super) has_jitter: bool,
    pub(super) first_empty_done: bool,
    pub(super) jitter_us: u64,
    empty_var_us2: u64,
    log_k_q16: i64,
    pub(super) has_k: bool,
    pub(super) k_us: u64,
    pub(super) rho_milli: u32,
    pub(super) c_milli: u32,
    pub(super) dq_target_us: u64,

    // Bandwidth / BDP tracking (bytes/sec)
    pub(super) bw_ewma_bps: u64,
    pub(super) peak_bdp_q10: u64,
    last_mss: u32,

    // Phase state machine
    pub(super) phase: CopaAutoV3Phase,
    phase_start_us: u64,
    phase_deadline_us: u64,
    saved_cwnd_q10: u64,
    phase_pacing_bps: u64,

    // PROBE_EMPTY state
    empty_min_rtt_us: u64,
    empty_prev_cum_min_us: u64,
    empty_round_min_us: u64,
    empty_prev_round_min_us: u64,
    empty_round_start_us: u64,
    empty_flat_rounds: u32,
    empty_no_drop_rounds: u32,
    empty_idle_at_us: Option<u64>,
    empty_sample_until_us: Option<u64>,
    empty_stand_sum_us: u64,
    empty_stand_cnt: u32,
    empty_cur_bin: Option<(u64, u32)>,
    empty_prev_bin_min_us: Option<u32>,
    empty_diff_sum_us: u64,
    empty_diff_cnt: u32,
    last_empty_slot: Option<u64>,
    last_handover_probe_us: Option<u64>,
    base_shift_since_us: Option<u64>,
    passive_j_at_us: Option<u64>,
    empty_is_aligned: bool,

    // Passive low-flight j/R0 learning
    low_win_start_us: u64,
    low_min_us: u64,
    low_samples: u32,
    low_dq_sum_us: u64,
    low_windows: u32,
    raised_min_us: u64,
    raised_windows: u32,

    // Steady outer-loop 4-RTT update cycle
    cycle_round_start_us: u64,
    cycle_rounds: u32,
    cycle_dirty: bool,
    cycle_dq_sum_us: u64,
    cycle_raw_w_sum_us: u64,
    cycle_rate_sum_bps: u64,
    cycle_rate_cnt: u32,
    cycle_acks: u64,
    empty_q_streak: u32,

    // Scheme A (ProbeBW) state
    mu_ring: [u64; COPA_V3_MU_RING_SZ],
    mu_cnt: usize,
    mu_head: usize,
    pub(super) mu_hat_bps: u64,
    last_probebw_us: Option<u64>,
    probe_base_rate_bps: u64,
    probe_dq_before_us: u64,
    probe_obs_rate_sum: u64,
    probe_obs_rate_cnt: u32,
    probe_obs_max_rate: u64,
    probe_obs_max_dq_us: u64,
    probe_escalations: u32,
    cap_drop_rounds: u32,
    cap_drop_rate_sum: u64,
    cap_drop_rate_cnt: u32,
    cap_drop_round_start_us: Option<u64>,

    // Scheme B (Multi-scale Queue-Diffusion) state
    diff_bins: [DiffBin; COPA_V3_DIFF_BIN_RING],
    diff_bin_cnt: usize,
    diff_bin_head: usize,
    cur_bin_idx: u64,
    cur_bin_min_raw_dq_us: u32,
    cur_bin_valid: bool,
    diff_dw: [[i32; COPA_V3_DIFF_WIN]; COPA_V3_DIFF_SCALES],
    diff_abs_cnt: [usize; COPA_V3_DIFF_SCALES],
    diff_abs_head: [usize; COPA_V3_DIFF_SCALES],
    cycle_diff_samples: u32,
    quiet_diff_cycles: u32,
    pub(super) diff_vw_us: u64,
    diff_suppress_until_us: u64,
    diff_cwnd_ref_q10: u64,
    diff_cwnd_ref_us: Option<u64>,

    // Hybrid on-demand ignition, idle safety gate & j-jump guard
    pub(super) recent_cwnd_max: MinMax,
    j_jump_round_start_us: Option<u64>,
    j_jump_dq_sum_us: u64,
    j_jump_dq_cnt: u32,
    j_jump_rounds: u32,
    app_lim_since_us: Option<u64>,
    pub(super) idle_wakeup_pending: bool,
    idle_wakeup_start_us: Option<u64>,
    idle_r0_check_until_us: Option<u64>,
    idle_r0_min_us: u64,
    idle_r0_samples: u32,
    quiet_empty_rtts: u32,
    quiet_empty_round_us: Option<u64>,
    low_j_streak: u32,
    low_j_sum_us: u64,
}

#[inline]
fn fixed_j(cfg: &CopaV3Cfg) -> bool {
    cfg.jitter_us >= 0
}

#[inline]
fn fixed_j_us(cfg: &CopaV3Cfg) -> u64 {
    if cfg.jitter_us > 0 {
        (cfg.jitter_us as u64).min(100_000)
    } else {
        0
    }
}

#[inline]
fn div_u128_to_u64(num: u128, den: u64) -> u64 {
    if den == 0 {
        0
    } else {
        (num / u128::from(den)) as u64
    }
}

impl CopaV3State {
    pub(super) fn new(mut cfg: CopaV3Cfg, now_us: u64, init_cwnd_pkts: u32) -> Self {
        let cwnd = init_cwnd_pkts.max(COPA_V3_MIN_CWND_PKTS);
        if cfg.theta_milli < 10 || cfg.theta_milli > 995 {
            cfg.theta_milli = 500;
        }
        if cfg.init_delta_q20 < COPA_V3_DELTA_MIN_Q20 || cfg.init_delta_q20 > COPA_V3_DELTA_MAX_Q20 {
            cfg.init_delta_q20 = COPA_V3_DELTA_INIT_Q20;
        }
        let has_fixed_j = fixed_j(&cfg);
        let init_j = if has_fixed_j { fixed_j_us(&cfg) } else { 0 };

        Self {
            cfg,
            cwnd_q10: u64::from(cwnd) << 10,
            delta_q20: cfg.init_delta_q20,
            delta_run_q20: 0,
            velocity: 1,
            direction: Direction::None,
            same_direction: 0,
            last_rec_time_us: None,
            last_rec_cwnd_q10: 0,
            slow_start: true,
            ss_confirm_since_us: None,
            dec_round_start_us: None,
            dec_round_floor_q10: 0,
            win_rtt_min: MinMax::default(),
            recent_rtt_min: MinMax::default(),
            rtt_standing: MinMax::default(),
            rtt_max: MinMax::default(),
            base_rtt_us: 0,
            standing_us: 0,
            srtt_us: 0,
            dq_us: 0,
            last_time_us: now_us,
            loaded_since_us: None,
            last_loaded_ack_us: None,
            last_app_limited_us: None,
            seen_app_limited: false,
            last_ack_app_limited: false,
            competitive: false,
            last_nearly_empty_us: now_us,
            last_comp_backoff_us: None,
            delta_before_comp_backoff: None,
            has_jitter: has_fixed_j,
            first_empty_done: has_fixed_j,
            jitter_us: init_j,
            empty_var_us2: 0,
            log_k_q16: 0,
            has_k: false,
            k_us: 0,
            rho_milli: 500,
            c_milli: 0,
            dq_target_us: 0,
            bw_ewma_bps: 0,
            peak_bdp_q10: 0,
            last_mss: 1448,
            phase: CopaAutoV3Phase::Cruise,
            phase_start_us: 0,
            phase_deadline_us: 0,
            saved_cwnd_q10: 0,
            phase_pacing_bps: 0,
            empty_min_rtt_us: 0,
            empty_prev_cum_min_us: 0,
            empty_round_min_us: 0,
            empty_prev_round_min_us: 0,
            empty_round_start_us: 0,
            empty_flat_rounds: 0,
            empty_no_drop_rounds: 0,
            empty_idle_at_us: None,
            empty_sample_until_us: None,
            empty_stand_sum_us: 0,
            empty_stand_cnt: 0,
            empty_cur_bin: None,
            empty_prev_bin_min_us: None,
            empty_diff_sum_us: 0,
            empty_diff_cnt: 0,
            last_empty_slot: None,
            last_handover_probe_us: None,
            base_shift_since_us: None,
            passive_j_at_us: None,
            empty_is_aligned: false,
            low_win_start_us: 0,
            low_min_us: 0,
            low_samples: 0,
            low_dq_sum_us: 0,
            low_windows: 0,
            raised_min_us: 0,
            raised_windows: 0,
            cycle_round_start_us: now_us,
            cycle_rounds: 0,
            cycle_dirty: false,
            cycle_dq_sum_us: 0,
            cycle_raw_w_sum_us: 0,
            cycle_rate_sum_bps: 0,
            cycle_rate_cnt: 0,
            cycle_acks: 0,
            empty_q_streak: 0,
            mu_ring: [0; COPA_V3_MU_RING_SZ],
            mu_cnt: 0,
            mu_head: 0,
            mu_hat_bps: 0,
            last_probebw_us: None,
            probe_base_rate_bps: 0,
            probe_dq_before_us: 0,
            probe_obs_rate_sum: 0,
            probe_obs_rate_cnt: 0,
            probe_obs_max_rate: 0,
            probe_obs_max_dq_us: 0,
            probe_escalations: 0,
            cap_drop_rounds: 0,
            cap_drop_rate_sum: 0,
            cap_drop_rate_cnt: 0,
            cap_drop_round_start_us: None,
            diff_bins: [DiffBin::default(); COPA_V3_DIFF_BIN_RING],
            diff_bin_cnt: 0,
            diff_bin_head: 0,
            cur_bin_idx: 0,
            cur_bin_min_raw_dq_us: 0,
            cur_bin_valid: false,
            diff_dw: [[0; COPA_V3_DIFF_WIN]; COPA_V3_DIFF_SCALES],
            diff_abs_cnt: [0; COPA_V3_DIFF_SCALES],
            diff_abs_head: [0; COPA_V3_DIFF_SCALES],
            cycle_diff_samples: 0,
            quiet_diff_cycles: 0,
            diff_vw_us: 0,
            diff_suppress_until_us: 0,
            diff_cwnd_ref_q10: 0,
            diff_cwnd_ref_us: None,
            recent_cwnd_max: MinMax::default(),
            j_jump_round_start_us: None,
            j_jump_dq_sum_us: 0,
            j_jump_dq_cnt: 0,
            j_jump_rounds: 0,
            app_lim_since_us: None,
            idle_wakeup_pending: false,
            idle_wakeup_start_us: None,
            idle_r0_check_until_us: None,
            idle_r0_min_us: 0,
            idle_r0_samples: 0,
            quiet_empty_rtts: 0,
            quiet_empty_round_us: None,
            low_j_streak: 0,
            low_j_sum_us: 0,
        }
    }

    #[inline]
    fn reset_velocity(&mut self) {
        self.velocity = 1;
        self.direction = Direction::None;
        self.same_direction = 0;
        self.last_rec_time_us = None;
    }

    #[inline]
    fn reset_cycle(&mut self, now_us: u64) {
        self.cycle_round_start_us = now_us;
        self.cycle_rounds = 0;
        self.cycle_dirty = false;
        self.cycle_dq_sum_us = 0;
        self.cycle_raw_w_sum_us = 0;
        self.cycle_rate_sum_bps = 0;
        self.cycle_rate_cnt = 0;
        self.cycle_acks = 0;
        self.cycle_diff_samples = 0;
    }

    #[inline]
    fn reset_diffusion(&mut self) {
        self.diff_bin_cnt = 0;
        self.diff_bin_head = 0;
        self.cur_bin_valid = false;
        self.diff_abs_cnt = [0; COPA_V3_DIFF_SCALES];
        self.diff_abs_head = [0; COPA_V3_DIFF_SCALES];
        self.diff_vw_us = 0;
    }

    /// Scheme A: record one unbiased ProbeBW capacity sample `C_m` [bytes/s]
    /// and recompute trimmed mean `mu_hat_bps`.
    pub(super) fn record_mu_sample(&mut self, rate_bps: u64) {
        if rate_bps == 0 {
            return;
        }
        // Regime-shift detection: if two consecutive samples differ by >1.5x from mu_hat, flush
        if self.mu_cnt >= 3 && self.mu_hat_bps > 0 {
            let prev = self.mu_ring[(self.mu_head + COPA_V3_MU_RING_SZ - 1) % COPA_V3_MU_RING_SZ];
            let both_high = rate_bps.saturating_mul(2) > self.mu_hat_bps.saturating_mul(3)
                && prev.saturating_mul(2) > self.mu_hat_bps.saturating_mul(3);
            let both_low = rate_bps.saturating_mul(3) < self.mu_hat_bps.saturating_mul(2)
                && prev.saturating_mul(3) < self.mu_hat_bps.saturating_mul(2);
            if both_high || both_low {
                self.mu_ring[0] = prev;
                self.mu_ring[1] = rate_bps;
                self.mu_cnt = 2;
                self.mu_head = 2;
                self.mu_hat_bps = (prev + rate_bps) / 2;
                return;
            }
        }

        self.mu_ring[self.mu_head] = rate_bps;
        self.mu_head = (self.mu_head + 1) % COPA_V3_MU_RING_SZ;
        if self.mu_cnt < COPA_V3_MU_RING_SZ {
            self.mu_cnt += 1;
        }

        let n = self.mu_cnt;
        let mut tmp = [0u64; COPA_V3_MU_RING_SZ];
        tmp[..n].copy_from_slice(&self.mu_ring[..n]);
        tmp[..n].sort_unstable();

        let (lo, hi) = if n >= 4 { (1, n - 1) } else { (0, n) };
        let sum: u64 = tmp[lo..hi].iter().sum();
        self.mu_hat_bps = sum / (hi - lo) as u64;
    }

    /// Scheme B: close one 10-ms queue-delay bin and update multi-scale signed `dW` rings.
    pub(super) fn diff_push_bin(&mut self, bin_idx: u64, min_raw_dq_us: u32, busy_floor_us: u64) {
        const LAG_LO: [u32; COPA_V3_DIFF_SCALES] = [1, 3, 12];
        const LAG_HI: [u32; COPA_V3_DIFF_SCALES] = [2, 6, 20];
        const LAG_NOM: [u32; COPA_V3_DIFF_SCALES] = [1, 4, 16];

        let j_u32 = self.jitter_us as u32;
        let cur_w = min_raw_dq_us.saturating_sub(j_u32);

        for s in 0..COPA_V3_DIFF_SCALES {
            let mut best_diff = 1000u32;
            let mut found = false;
            let mut found_w = 0u32;
            let mut found_lag = LAG_NOM[s];

            for i in 0..self.diff_bin_cnt {
                let pos =
                    (self.diff_bin_head + COPA_V3_DIFF_BIN_RING - 1 - i) % COPA_V3_DIFF_BIN_RING;
                let p_idx = self.diff_bins[pos].idx;
                if bin_idx <= p_idx {
                    continue;
                }
                let lag = bin_idx - p_idx;
                if lag > u64::from(LAG_HI[s]) {
                    break;
                }
                if lag >= u64::from(LAG_LO[s]) {
                    let lag_u32 = lag as u32;
                    let d = lag_u32.abs_diff(LAG_NOM[s]);
                    if !found || d < best_diff {
                        found_w = self.diff_bins[pos].min_raw_dq_us.saturating_sub(j_u32);
                        found_lag = lag_u32;
                        best_diff = d;
                        found = true;
                        if d == 0 {
                            break;
                        }
                    }
                }
            }

            if found && (u64::from(found_w) > busy_floor_us || u64::from(cur_w) > busy_floor_us) {
                let mut sdw = i64::from(cur_w) - i64::from(found_w);
                if found_lag != LAG_NOM[s] && sdw != 0 {
                    let scale_q10 = int_sqrt64((u64::from(LAG_NOM[s]) << 20) / u64::from(found_lag));
                    sdw = if sdw > 0 {
                        (((sdw as u64) * scale_q10) >> 10) as i64
                    } else {
                        -(((((-sdw) as u64) * scale_q10) >> 10) as i64)
                    };
                }
                sdw = sdw.clamp(-200_000, 200_000);
                let head = self.diff_abs_head[s];
                self.diff_dw[s][head] = sdw as i32;
                self.diff_abs_head[s] = (head + 1) % COPA_V3_DIFF_WIN;
                if self.diff_abs_cnt[s] < COPA_V3_DIFF_WIN {
                    self.diff_abs_cnt[s] += 1;
                }
                self.cycle_diff_samples += 1;
            }
        }

        self.diff_bins[self.diff_bin_head] = DiffBin {
            idx: bin_idx,
            min_raw_dq_us,
        };
        self.diff_bin_head = (self.diff_bin_head + 1) % COPA_V3_DIFF_BIN_RING;
        if self.diff_bin_cnt < COPA_V3_DIFF_BIN_RING {
            self.diff_bin_cnt += 1;
        }
    }

    /// Scheme B: compute multi-scale diffusion rate `v_W` [us] across `dt = 10 / 40 / 160 ms`.
    pub(super) fn compute_diffusion_vw(&self) -> Option<u64> {
        const DT_US: [u64; COPA_V3_DIFF_SCALES] = [10_000, 40_000, 160_000];
        let mut raw_var = [0u64; COPA_V3_DIFF_SCALES];
        let mut vws = [0u64; COPA_V3_DIFF_SCALES];
        let mut has_s = [false; COPA_V3_DIFF_SCALES];
        let mut valid_cnt = 0usize;

        for s in 0..COPA_V3_DIFF_SCALES {
            let n = self.diff_abs_cnt[s];
            if n < 4 {
                continue;
            }
            has_s[s] = true;
            let signed_sum: i64 = self.diff_dw[s][..n].iter().map(|&v| i64::from(v)).sum();
            let drift = signed_sum / n as i64;
            let mut tmp = [0u32; COPA_V3_DIFF_WIN];
            for (i, dst) in tmp[..n].iter_mut().enumerate() {
                let dev = i64::from(self.diff_dw[s][i]) - drift;
                *dst = dev.unsigned_abs() as u32;
            }
            tmp[..n].sort_unstable();

            let (trim, factor_pct) = if n >= 16 {
                (2usize, 185u64)
            } else if n >= 8 {
                (1usize, 178u64)
            } else {
                (0usize, 157u64)
            };
            let lo = trim;
            let hi = n - trim;
            let sum: u64 = tmp[lo..hi].iter().map(|&v| u64::from(v)).sum();
            let mean_abs = (sum / (hi - lo) as u64).min(500_000);
            let var_us2 = (factor_pct * mean_abs * mean_abs) / 100;
            raw_var[s] = var_us2;
            let net_var = var_us2.saturating_sub(self.empty_var_us2);
            vws[valid_cnt] = net_var / (2 * DT_US[s]);
            valid_cnt += 1;
        }

        if valid_cnt == 0 {
            return None;
        }

        // Bounded-noise rejection: white jitter / D/D/1 sawtooth has flat/bounded variance across scales
        if has_s[0] && (has_s[1] || has_s[2]) {
            let longer_var = (if has_s[1] { raw_var[1] } else { 0 })
                .max(if has_s[2] { raw_var[2] } else { 0 });
            if longer_var.saturating_mul(100) <= raw_var[0].saturating_mul(115) {
                return Some(0);
            }
        }

        vws[..valid_cnt].sort_unstable();
        if valid_cnt == 3 {
            Some(vws[1])
        } else {
            Some(vws[0])
        }
    }

    /// Smooth `k_us` in log domain (`beta = 0.3`); tiny `k_sample_us` decays toward `0`.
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
            self.log_k_q16 = (7 * self.log_k_q16 + 3 * lk) / 10;
        }
        self.k_us = (copa_exp_q16(self.log_k_q16) >> COPA_Q16_SHIFT).max(15);
    }

    pub(super) fn pacing_rate_bps(&self, mss: u32) -> u64 {
        let stand = self.standing_us;
        let cwnd_bytes = ((self.cwnd_q10 as u128) * u128::from(mss)) >> 10;
        if self.phase != CopaAutoV3Phase::Cruise && self.phase_pacing_bps > 0 {
            return self.phase_pacing_bps;
        }
        if stand == 0 {
            return 0;
        }
        div_u128_to_u64(cwnd_bytes * 2_000_000u128, stand)
    }

    pub(super) fn on_loss(&mut self, now_us: u64, persistent: bool) {
        if persistent {
            self.phase = CopaAutoV3Phase::Cruise;
            self.phase_pacing_bps = 0;
            self.competitive = false;
            self.last_nearly_empty_us = now_us;
            self.delta_before_comp_backoff = None;
            self.cwnd_q10 = u64::from(COPA_V3_MIN_CWND_PKTS) << 10;
            self.slow_start = true;
            self.ss_confirm_since_us = None;
            self.loaded_since_us = None;
            self.peak_bdp_q10 = 0;
            self.reset_velocity();
            self.reset_cycle(now_us);
            return;
        }

        if !self.competitive {
            return;
        }

        if self
            .last_comp_backoff_us
            .is_some_and(|last| now_us < last.saturating_add(self.srtt_us))
        {
            return;
        }
        self.delta_before_comp_backoff = Some(self.delta_q20);
        self.delta_q20 = self.delta_q20.saturating_mul(2).min(COPA_V3_DELTA_MAX_Q20);
        self.last_comp_backoff_us = Some(now_us);
    }

    pub(super) fn on_spurious_loss(&mut self) {
        if self.competitive
            && let Some(prev) = self.delta_before_comp_backoff.take()
        {
            self.delta_q20 = prev;
        }
    }

    fn observe_low(&mut self, now_us: u64, rtt_us: u64, low_flight: bool) {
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

        if self.low_min_us > base + self.jitter_us + 5000u64.max(base / 4) {
            self.raised_min_us = if self.raised_windows > 0 {
                self.raised_min_us.min(self.low_min_us)
            } else {
                self.low_min_us
            };
            self.raised_windows += 1;
            if self.raised_windows >= 3 {
                self.base_rtt_us = self.raised_min_us;
                self.win_rtt_min.reset(now_us, self.base_rtt_us);
                self.recent_rtt_min.reset(now_us, self.base_rtt_us);
                self.raised_windows = 0;
                self.k_us = 0;
                self.has_k = false;
                self.dq_target_us = 0;
                self.delta_run_q20 = 0;
                self.reset_diffusion();
                self.reset_cycle(now_us);
            }
            return;
        }
        self.raised_windows = 0;
        if fixed_j(&self.cfg) {
            return;
        }
        self.low_dq_sum_us += self.low_min_us.saturating_sub(base);
        self.low_windows += 1;
        if self.low_windows == 3 {
            let j = (self.low_dq_sum_us / 3).min(COPA_V3_MAX_JITTER_US);
            self.jitter_us = if self.has_jitter {
                (3 * self.jitter_us + j) / 4
            } else {
                j
            };
            self.has_jitter = true;
            self.low_j_streak = 0;
            self.low_j_sum_us = 0;
            self.first_empty_done = true;
            self.passive_j_at_us = Some(now_us);
            self.low_windows = 0;
            self.low_dq_sum_us = 0;
        }
    }

    fn start_probe_empty(&mut self, now_us: u64, mss: u32, aligned: bool) {
        let srtt = self.srtt_us.max(10_000);
        let base = if self.base_rtt_us > 0 {
            self.base_rtt_us
        } else {
            srtt
        };
        let cwnd_bytes = ((self.cwnd_q10 as u128) * u128::from(mss)) >> 10;
        let cwnd_rate = div_u128_to_u64(cwnd_bytes * 1_000_000u128, self.standing_us.max(base));
        let ref_bw = if self.bw_ewma_bps > 0 {
            self.bw_ewma_bps.min((cwnd_rate * 3) / 2)
        } else {
            cwnd_rate
        };
        let min_rate = (u64::from(COPA_V3_MIN_CWND_PKTS) * u64::from(mss) * 1_000_000) / srtt;
        let dur = (6 * srtt).clamp(180_000, 650_000);

        self.phase = CopaAutoV3Phase::ProbeEmpty;
        self.phase_start_us = now_us;
        self.phase_deadline_us = now_us + dur;
        self.saved_cwnd_q10 = self.cwnd_q10;
        self.phase_pacing_bps = ((ref_bw * 70) / 100).max(min_rate);

        self.empty_min_rtt_us = 0;
        self.empty_prev_cum_min_us = 0;
        self.empty_round_min_us = 0;
        self.empty_prev_round_min_us = 0;
        self.empty_round_start_us = now_us;
        self.empty_flat_rounds = 0;
        self.empty_no_drop_rounds = 0;
        self.empty_idle_at_us = None;
        self.empty_sample_until_us = None;
        self.empty_stand_sum_us = 0;
        self.empty_stand_cnt = 0;
        self.empty_cur_bin = None;
        self.empty_prev_bin_min_us = None;
        self.empty_diff_sum_us = 0;
        self.empty_diff_cnt = 0;
        self.empty_is_aligned = aligned;
        self.cycle_dirty = true;
    }

    fn finish_probe_empty(&mut self, now_us: u64) {
        let base = self.base_rtt_us;
        let shift_thresh = 5000u64.max((base * 15) / 100);
        let flat_rose =
            self.empty_flat_rounds >= 2 && self.empty_min_rtt_us > base + shift_thresh;
        let stuck_rose = self.empty_no_drop_rounds >= 2
            && self.saved_cwnd_q10 <= (6u64 << 10)
            && self.empty_min_rtt_us > base + 15_000u64.max(base / 4);
        let base_rose = flat_rose || stuck_rose;
        let new_base = if base_rose {
            self.empty_min_rtt_us
        } else if self.empty_min_rtt_us > 0 && self.empty_min_rtt_us < base {
            self.empty_min_rtt_us
        } else {
            base
        };

        if base_rose {
            self.base_rtt_us = new_base;
            self.win_rtt_min.reset(now_us, new_base);
            self.recent_rtt_min.reset(now_us, new_base);
            self.competitive = false;
            self.last_nearly_empty_us = now_us;
            self.base_shift_since_us = None;
            self.k_us = 0;
            self.has_k = false;
            self.dq_target_us = 0;
            self.delta_run_q20 = 0;
            self.delta_q20 = self.cfg.init_delta_q20;
            self.reset_diffusion();
        } else if new_base < base {
            self.base_rtt_us = new_base;
        }

        if !fixed_j(&self.cfg) && self.empty_stand_cnt >= 2 {
            let old_j = self.jitter_us;
            let mean_stand = self.empty_stand_sum_us / u64::from(self.empty_stand_cnt);
            let measured_j = mean_stand
                .saturating_sub(new_base)
                .min(COPA_V3_MAX_JITTER_US);

            if !self.has_jitter || !self.first_empty_done {
                self.jitter_us = measured_j;
            } else if self.empty_is_aligned {
                self.jitter_us = (self.jitter_us + measured_j) / 2;
            } else {
                self.jitter_us = (self.jitter_us + 3 * measured_j) / 4;
            }
            self.has_jitter = true;
            self.low_j_streak = 0;
            self.low_j_sum_us = 0;

            if self.cfg.variant == CopaAutoV3Variant::Hybrid
                && !base_rose
                && self.jitter_us >= 2500
                && self.jitter_us > old_j + 1500
            {
                let bdp_pkts = (self.peak_bdp_q10 >> 10)
                    .max(self.saved_cwnd_q10 >> 10)
                    .max(16);
                let sd = div_u128_to_u64(
                    u128::from(new_base + self.jitter_us) << 20,
                    bdp_pkts * self.jitter_us,
                );
                let sd_clamped =
                    (sd.min(u64::from(COPA_V3_DELTA_MAX_Q20)) as u32).clamp(15_729, COPA_V3_DELTA_MAX_Q20);
                if self.delta_q20 > sd_clamped {
                    self.delta_q20 = sd_clamped;
                    self.delta_run_q20 = sd_clamped;
                }
                self.idle_wakeup_pending = true;
                self.idle_wakeup_start_us = Some(now_us);
            }
        }
        self.first_empty_done = true;

        if self.empty_diff_cnt >= 2 {
            let mean_abs = self.empty_diff_sum_us / u64::from(self.empty_diff_cnt);
            let var_us2 = (157 * mean_abs.min(500_000) * mean_abs.min(500_000)) / 100;
            self.empty_var_us2 = if self.empty_var_us2 > 0 {
                (self.empty_var_us2 + var_us2) / 2
            } else {
                var_us2
            };
        }

        self.cwnd_q10 = self
            .saved_cwnd_q10
            .max(u64::from(COPA_V3_MIN_CWND_PKTS) << 10);
        self.phase = CopaAutoV3Phase::Cruise;
        self.phase_pacing_bps = 0;
        self.last_nearly_empty_us = now_us;
        self.diff_suppress_until_us = now_us + self.srtt_us.max(20_000);
        self.reset_velocity();
        self.reset_cycle(now_us);
    }

    fn start_probe_bw(&mut self, now_us: u64, mss: u32) {
        let stand = self.standing_us.max(self.base_rtt_us.max(10_000));
        let cwnd_bytes = ((self.cwnd_q10 as u128) * u128::from(mss)) >> 10;
        let cwnd_rate = div_u128_to_u64(cwnd_bytes * 1_000_000u128, stand);
        let base_rate = if self.bw_ewma_bps > 0 {
            self.bw_ewma_bps.max((cwnd_rate * 8) / 10)
        } else {
            cwnd_rate
        };
        let srtt = self.srtt_us.max(10_000);

        if base_rate == 0 {
            return;
        }

        self.phase = CopaAutoV3Phase::ProbeUp;
        self.phase_start_us = now_us;
        self.phase_deadline_us = now_us + srtt;
        self.saved_cwnd_q10 = self.cwnd_q10;
        self.probe_base_rate_bps = base_rate;
        self.probe_dq_before_us = self.dq_us;
        self.probe_obs_rate_sum = 0;
        self.probe_obs_rate_cnt = 0;
        self.probe_obs_max_rate = 0;
        self.probe_obs_max_dq_us = 0;
        self.phase_pacing_bps = (base_rate * 125) / 100;
        self.cwnd_q10 = ((self.saved_cwnd_q10 * 125) / 100 + (1u64 << 10)).clamp(
            u64::from(COPA_V3_MIN_CWND_PKTS) << 10,
            u64::from(COPA_V3_MAX_CWND_PKTS) << 10,
        );
        self.cycle_dirty = true;
    }

    fn outer_update(&mut self, mss: u32) {
        let base_rtt = self.base_rtt_us;
        if self.cycle_acks == 0 || base_rtt == 0 {
            return;
        }
        let mut j = self.jitter_us;
        let cycle_dq_us = self.cycle_dq_sum_us / self.cycle_acks;

        if !fixed_j(&self.cfg) && self.has_jitter && self.jitter_us > 0 {
            if cycle_dq_us * 100 < self.jitter_us * 70 {
                self.low_j_sum_us += cycle_dq_us;
                self.low_j_streak += 1;
                if self.low_j_streak >= 5 {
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

        let mut pkt_us = 0u64;
        let mut bdp_pkts = 0u64;
        if self.bw_ewma_bps > 0 && mss > 0 {
            let bdp_bytes = div_u128_to_u64(
                u128::from(self.bw_ewma_bps) * u128::from(base_rtt),
                1_000_000,
            );
            bdp_pkts = bdp_bytes / u64::from(mss);
            pkt_us = (u64::from(mss) * 1_000_000) / self.bw_ewma_bps;
        }

        let mut k_sample_us = 0u64;
        let mut have_k_sample = false;

        if self.cfg.variant == CopaAutoV3Variant::ProbeBw {
            if self.mu_hat_bps > 0 && self.cycle_rate_cnt > 0 {
                let lambda_bps = self.cycle_rate_sum_bps / u64::from(self.cycle_rate_cnt);
                let mu_pkt_us = if mss > 0 {
                    (u64::from(mss) * 1_000_000) / self.mu_hat_bps
                } else {
                    pkt_us
                };
                let dd1_floor = 500u64.max(2 * mu_pkt_us);
                let raw_rho_m = div_u128_to_u64(u128::from(lambda_bps) * 1000, self.mu_hat_bps);
                let rho_m = raw_rho_m.clamp(50, 990) as u32;
                self.rho_milli = rho_m;

                if raw_rho_m >= 980 && cycle_w_us <= 2000u64.max(dd1_floor * 2) {
                    k_sample_us = 0;
                    self.c_milli = 0;
                } else if cycle_w_us <= dd1_floor && rho_m >= 900 {
                    k_sample_us = 0;
                    self.c_milli = 0;
                } else if cycle_w_us > 0 {
                    k_sample_us = (cycle_w_us * u64::from(1000 - rho_m)) / u64::from(rho_m);
                    if mss > 0 {
                        let c_m = ((self.mu_hat_bps / u64::from(mss)) * k_sample_us) / 1000;
                        self.c_milli = c_m.min(1_000_000) as u32;
                    }
                } else {
                    k_sample_us = 0;
                    self.c_milli = 0;
                }
                have_k_sample = true;
            }
        } else {
            let raw_w_mean = self.cycle_raw_w_sum_us / self.cycle_acks;
            let dd1_floor = 500u64.max(2 * pkt_us);
            let mut dd1_confirmed_by_mu = false;

            if self.cfg.variant == CopaAutoV3Variant::Hybrid
                && self.mu_hat_bps > 0
                && self.cycle_rate_cnt > 0
            {
                let lambda_bps = self.cycle_rate_sum_bps / u64::from(self.cycle_rate_cnt);
                if lambda_bps.saturating_mul(100) >= self.mu_hat_bps.saturating_mul(96)
                    && cycle_w_us <= 1500u64.max(dd1_floor * 2)
                {
                    dd1_confirmed_by_mu = true;
                }
            }

            if (self.cycle_diff_samples == 0 && cycle_w_us <= dd1_floor) || dd1_confirmed_by_mu {
                self.diff_vw_us = 0;
                k_sample_us = 0;
                self.c_milli = 0;
                have_k_sample = true;
                self.quiet_diff_cycles += 1;
                if self.quiet_diff_cycles >= 2 {
                    self.reset_diffusion();
                }
            } else {
                let vw_opt = self.compute_diffusion_vw();
                self.quiet_diff_cycles = 0;
                self.diff_vw_us = vw_opt.unwrap_or(0);
                if let Some(vw_us) = vw_opt.filter(|&v| v > 0) {
                    let eff_w = cycle_w_us.max(raw_w_mean).max(1);
                    let one_minus_rho_m = ((vw_us * 1000) / eff_w).min(400);
                    let rho_m = (1000 - one_minus_rho_m).clamp(600, 960) as u32;

                    self.rho_milli = rho_m;
                    if cycle_w_us <= dd1_floor.max(1200) && vw_us < 35 {
                        k_sample_us = 0;
                    } else {
                        k_sample_us = (vw_us * 1000) / u64::from(rho_m);
                    }
                    if mss > 0 && self.bw_ewma_bps > 0 {
                        let mu_est_pkts =
                            (self.bw_ewma_bps * 1000) / (u64::from(mss) * u64::from(rho_m));
                        self.c_milli = ((mu_est_pkts * k_sample_us) / 1000).min(1_000_000) as u32;
                    }
                    have_k_sample = true;
                } else if self.cfg.variant == CopaAutoV3Variant::Hybrid
                    && !self.has_k
                    && self.mu_hat_bps > 0
                    && self.cycle_rate_cnt > 0
                    && cycle_w_us > dd1_floor
                {
                    let lambda_bps = self.cycle_rate_sum_bps / u64::from(self.cycle_rate_cnt);
                    let rho_m = div_u128_to_u64(u128::from(lambda_bps) * 1000, self.mu_hat_bps)
                        .clamp(100, 980) as u32;
                    self.rho_milli = rho_m;
                    k_sample_us = (cycle_w_us * u64::from(1000 - rho_m)) / u64::from(rho_m);
                    have_k_sample = true;
                } else if cycle_w_us <= dd1_floor {
                    k_sample_us = 0;
                    self.c_milli = 0;
                    have_k_sample = true;
                }
            }
        }

        if have_k_sample {
            self.smooth_k(k_sample_us);
        }

        let r0_prime = base_rtt + j;
        let dd1_floor = 500u64.max(2 * pkt_us);
        let mut target_us = if self.has_k && self.k_us > 0 {
            copa_target_dq_us(j, self.k_us, r0_prime, self.cfg.theta_milli)
        } else {
            j
        };

        if j >= 1000 && cycle_w_us <= 500u64.max(pkt_us) {
            self.empty_q_streak += 1;
            if target_us <= j + 1500 {
                target_us = j + 1500u64.max(j / 4);
            }
        } else {
            self.empty_q_streak = 0;
        }

        self.dq_target_us = target_us;

        if target_us == 0
            || (j < 1000 && target_us <= j + dd1_floor && cycle_dq_us <= j + dd1_floor)
        {
            let cur = if self.delta_run_q20 > 0 {
                self.delta_run_q20
            } else {
                self.delta_q20
            };
            let next = ((cur * 5) / 4).min(COPA_V3_DELTA_MAX_Q20);
            self.delta_run_q20 = next;
            self.delta_q20 = next;
            return;
        }

        // Paper Prop. 9 AIMD outer loop on 1/delta
        let eff_dq = cycle_dq_us.max(10);
        let cur_d = if self.delta_run_q20 > 0 {
            self.delta_run_q20
        } else {
            self.delta_q20
        };
        let next_d = if eff_dq >= target_us {
            let err_q16 = copa_ln_ratio_q16(eff_dq, target_us).clamp(0, COPA_V3_MAX_STEP_Q16);
            let mult_q16 = copa_exp_q16(err_q16 >> 2);
            let nd = div_u128_to_u64(u128::from(cur_d) * u128::from(mult_q16), 1 << COPA_Q16_SHIFT);
            (nd.min(u64::from(COPA_V3_DELTA_MAX_Q20)) as u32)
                .clamp(COPA_V3_DELTA_MIN_Q20, COPA_V3_DELTA_MAX_Q20)
        } else {
            let err_q16 = copa_ln_ratio_q16(target_us, eff_dq).clamp(0, COPA_V3_MAX_STEP_Q16);
            let mut inv_q16 = ((1u128 << 36) / u128::from(cur_d.max(1))) as u64;
            let a_pkts = if j >= 2500 && self.empty_q_streak >= 2 && bdp_pkts > 60 {
                (bdp_pkts / 6).max(10).min(100)
            } else {
                10
            };
            inv_q16 += a_pkts * (err_q16 as u64);
            let nd = ((1u128 << 36) / u128::from(inv_q16.max(1))) as u32;
            nd.clamp(COPA_V3_DELTA_MIN_Q20, COPA_V3_DELTA_MAX_Q20)
        };
        self.delta_run_q20 = next_d;
        self.delta_q20 = next_d;
    }

    fn update_mode(&mut self, now_us: u64, recent_min_us: u64) {
        if !self.cfg.mode_switching {
            return;
        }
        let rtt_max_us = self.rtt_max.get();
        let base = self.base_rtt_us;
        let span_us = rtt_max_us.saturating_sub(base);
        let dq_us = self.dq_us;
        let shift_thresh = 5000u64.max((base * 15) / 100);
        let floor_shifted = base > 0
            && recent_min_us > base + shift_thresh.max(10_000)
            && self
                .last_handover_probe_us
                .is_none_or(|t| now_us >= t + 4_000_000);

        if self.phase == CopaAutoV3Phase::ProbeEmpty || floor_shifted {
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

        let want_comp = now_us > self.last_nearly_empty_us
            && (now_us - self.last_nearly_empty_us) > 10 * self.srtt_us;
        if want_comp != self.competitive {
            self.competitive = want_comp;
            if want_comp {
                self.phase = CopaAutoV3Phase::Cruise;
                self.phase_pacing_bps = 0;
                self.delta_q20 = self.delta_q20.clamp(20_972, COPA_V3_DELTA_MAX_Q20);
                self.last_comp_backoff_us = None;
                self.delta_before_comp_backoff = None;
            } else {
                self.delta_before_comp_backoff = None;
                self.delta_q20 = if self.delta_run_q20 > 0 {
                    self.delta_run_q20
                } else {
                    self.cfg.init_delta_q20
                };
            }
        }
    }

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
        let had_rtt = self.base_rtt_us > 0;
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

        if self.base_rtt_us == 0 || rtt_sample_us < self.base_rtt_us {
            self.base_rtt_us = rtt_sample_us;
        }

        // Application-idle pause handling
        if had_rtt && now_us > prev_time && (now_us - prev_time) >= (4 * srtt_eff).max(300_000) {
            let gap_us = now_us - prev_time;

            self.phase = CopaAutoV3Phase::Cruise;
            self.phase_pacing_bps = 0;
            self.loaded_since_us = None;
            self.competitive = false;
            self.last_nearly_empty_us = now_us;
            if self.cfg.variant == CopaAutoV3Variant::Hybrid {
                self.idle_wakeup_pending = true;
                self.idle_wakeup_start_us = None;
                if gap_us >= 1_000_000 {
                    self.reset_diffusion();
                    self.mu_cnt = 0;
                    self.mu_head = 0;
                    self.mu_hat_bps = 0;
                    self.idle_r0_check_until_us = Some(now_us + srtt_eff);
                    self.idle_r0_min_us = if low_flight { rtt_sample_us } else { 0 };
                    self.idle_r0_samples = u32::from(low_flight);
                }
            }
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
                        .max(10u64 << 10)
                        .min(u64::from(COPA_V3_MAX_CWND_PKTS) << 10);
                }
                if decayed == 0 || self.cwnd_q10 < (decayed * 3) / 4 {
                    self.slow_start = true;
                    self.ss_confirm_since_us = None;
                }
                self.reset_velocity();
            }
            self.reset_cycle(now_us);
        }

        // Hybrid: complete 1-RTT empty-pipe base-RTT check after >= 1 s idle pause
        if self.cfg.variant == CopaAutoV3Variant::Hybrid
            && let Some(check_until) = self.idle_r0_check_until_us
        {
            if low_flight {
                if self.idle_r0_min_us == 0 || rtt_sample_us < self.idle_r0_min_us {
                    self.idle_r0_min_us = rtt_sample_us;
                }
                self.idle_r0_samples += 1;
            }
            if now_us >= check_until {
                let shift_thresh = 5000u64.max((self.base_rtt_us * 15) / 100);
                if self.idle_r0_samples >= 2
                    && self.idle_r0_min_us > self.base_rtt_us + self.jitter_us + shift_thresh
                {
                    self.base_rtt_us = self.idle_r0_min_us;
                    self.win_rtt_min.reset(now_us, self.base_rtt_us);
                    self.recent_rtt_min.reset(now_us, self.base_rtt_us);
                    self.k_us = 0;
                    self.has_k = false;
                    self.dq_target_us = 0;
                    self.delta_run_q20 = 0;
                    self.delta_q20 = self.cfg.init_delta_q20;
                }
                self.idle_r0_check_until_us = None;
            }
        }

        // Track loaded vs app-limited intervals
        if srtt_us > 4 * rtt_sample_us
            || self
                .last_loaded_ack_us
                .is_some_and(|t| now_us > t + (2 * srtt_eff).max(50_000))
        {
            self.loaded_since_us = None;
        }
        if !app_limited && srtt_us <= 4 * rtt_sample_us {
            if self.cfg.variant == CopaAutoV3Variant::Hybrid
                && self
                    .app_lim_since_us
                    .is_some_and(|t| now_us >= t + (4 * srtt_eff).max(250_000))
            {
                self.idle_wakeup_pending = true;
                self.idle_wakeup_start_us = Some(now_us);
            }
            self.app_lim_since_us = None;
            self.last_loaded_ack_us = Some(now_us);
            if self.loaded_since_us.is_none() {
                self.loaded_since_us = Some(now_us);
            }
        }
        self.last_ack_app_limited = app_limited;
        if app_limited {
            if self.app_lim_since_us.is_none() {
                self.app_lim_since_us = Some(now_us);
            }
            self.seen_app_limited = true;
            self.last_app_limited_us = Some(now_us);
        }

        self.observe_low(
            now_us,
            rtt_sample_us,
            low_flight
                && self.phase == CopaAutoV3Phase::Cruise
                && !self.competitive
                && srtt_us <= 4 * rtt_sample_us,
        );

        let win_rtt_min_us =
            self.win_rtt_min
                .update_min(COPA_V3_MIN_RTT_WIN_US, now_us, rtt_sample_us);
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
        let raw_dq_us = rtt_sample_us.saturating_sub(self.base_rtt_us);
        self.dq_us = dq_us;

        if rate_bps > 0 && (!app_limited || rate_bps > self.bw_ewma_bps) {
            self.bw_ewma_bps = if self.bw_ewma_bps > 0 {
                (7 * self.bw_ewma_bps + rate_bps) / 8
            } else {
                rate_bps
            };
            if mss > 0 {
                let bdp_bytes = div_u128_to_u64(
                    u128::from(self.bw_ewma_bps) * u128::from(self.base_rtt_us),
                    1_000_000,
                );
                let bdp_q10 = div_u128_to_u64(u128::from(bdp_bytes) << 10, u64::from(mss));
                if bdp_q10 > self.peak_bdp_q10 {
                    self.peak_bdp_q10 = bdp_q10;
                }
            }
        }

        self.update_mode(now_us, recent_min_us);

        // ==================== PHASE: PROBE_EMPTY (shared) ====================
        if self.phase == CopaAutoV3Phase::ProbeEmpty {
            let elapsed = now_us.saturating_sub(self.phase_start_us);
            let min_hold = srtt_us.max(25_000);

            if self.empty_min_rtt_us == 0 || rtt_sample_us < self.empty_min_rtt_us {
                self.empty_min_rtt_us = rtt_sample_us;
            }
            if self.empty_round_min_us == 0 || rtt_sample_us < self.empty_round_min_us {
                self.empty_round_min_us = rtt_sample_us;
            }

            if now_us >= self.empty_round_start_us + srtt_eff {
                if self.empty_round_min_us > 0 {
                    if self.empty_prev_round_min_us > 0 {
                        let diff = self.empty_prev_round_min_us.abs_diff(self.empty_round_min_us);
                        let tol = 1500u64.max(self.empty_round_min_us / 25);
                        if diff <= tol {
                            self.empty_flat_rounds += 1;
                        } else {
                            self.empty_flat_rounds = 0;
                        }
                    }
                    if self.empty_prev_cum_min_us > 0 {
                        let cum_tol = 1000u64.max(self.empty_min_rtt_us / 20);
                        if self.empty_prev_cum_min_us <= self.empty_min_rtt_us + cum_tol {
                            self.empty_no_drop_rounds += 1;
                        } else {
                            self.empty_no_drop_rounds = 0;
                        }
                    }
                    self.empty_prev_cum_min_us = self.empty_min_rtt_us;
                    self.empty_prev_round_min_us = self.empty_round_min_us;
                    self.empty_round_min_us = 0;
                }
                self.empty_round_start_us = now_us;
            }

            if self.empty_idle_at_us.is_none() && elapsed >= min_hold {
                let tol = 1000u64.max(self.base_rtt_us / 20);
                let back = standing_us <= self.base_rtt_us + self.jitter_us + tol;
                let plat = elapsed >= 2 * srtt_eff
                    && (self.empty_flat_rounds >= 2 || self.empty_no_drop_rounds >= 2);
                if back || plat {
                    let slen = (2 * srtt_us).clamp(60_000, 180_000);
                    self.empty_idle_at_us = Some(now_us);
                    self.empty_sample_until_us = Some((now_us + slen).min(self.phase_deadline_us));
                }
            }

            if self.empty_idle_at_us.is_some() {
                let bidx = now_us / COPA_V3_DIFF_BIN_US;
                self.empty_stand_sum_us += standing_us;
                self.empty_stand_cnt += 1;

                let rtt_cap = rtt_sample_us.min(10_000_000) as u32;
                match self.empty_cur_bin {
                    None => {
                        self.empty_cur_bin = Some((bidx, rtt_cap));
                    }
                    Some((cur_idx, cur_min)) if bidx == cur_idx => {
                        self.empty_cur_bin = Some((cur_idx, cur_min.min(rtt_cap)));
                    }
                    Some((cur_idx, cur_min)) => {
                        if let Some(prev_min) = self.empty_prev_bin_min_us
                            && bidx <= cur_idx + 2
                        {
                            self.empty_diff_sum_us += u64::from(cur_min.abs_diff(prev_min));
                            self.empty_diff_cnt += 1;
                        }
                        self.empty_prev_bin_min_us = Some(cur_min);
                        self.empty_cur_bin = Some((bidx, rtt_cap));
                    }
                }
            }

            if now_us >= self.phase_deadline_us
                || self
                    .empty_sample_until_us
                    .is_some_and(|until| now_us >= until)
            {
                self.finish_probe_empty(now_us);
            } else {
                let target_q10 =
                    ((self.saved_cwnd_q10 * 65) / 100).max(u64::from(COPA_V3_MIN_CWND_PKTS) << 10);
                let frac = ((elapsed * 1024) / srtt_eff).min(1024);
                self.cwnd_q10 = ((self.saved_cwnd_q10 * (1024 - frac)) + (target_q10 * frac)) >> 10;
                self.cwnd_q10 = self
                    .cwnd_q10
                    .max(u64::from(COPA_V3_MIN_CWND_PKTS) << 10);
                return (self.cwnd_q10 >> 10) as u32;
            }
        }

        // ==================== PHASE: PROBE_UP (Scheme A only) ====================
        if self.phase == CopaAutoV3Phase::ProbeUp {
            let elapsed = now_us.saturating_sub(self.phase_start_us);
            let abort_dq = self.probe_dq_before_us + 15_000u64.max(srtt_eff / 2);

            if dq_us > self.probe_obs_max_dq_us {
                self.probe_obs_max_dq_us = dq_us;
            }
            if now_us >= self.phase_deadline_us || (elapsed >= srtt_eff / 2 && dq_us > abort_dq) {
                self.phase = CopaAutoV3Phase::ProbeDrain;
                self.phase_start_us = now_us;
                self.phase_deadline_us = now_us + srtt_eff;
                let min_rate =
                    (u64::from(COPA_V3_MIN_CWND_PKTS) * u64::from(mss) * 1_000_000) / srtt_eff;
                self.phase_pacing_bps = ((self.probe_base_rate_bps * 80) / 100).max(min_rate);
                self.cwnd_q10 = self
                    .saved_cwnd_q10
                    .max(u64::from(COPA_V3_MIN_CWND_PKTS) << 10);
            }
            return (self.cwnd_q10 >> 10) as u32;
        }

        // ==================== PHASE: PROBE_DRAIN (Scheme A only) ====================
        if self.phase == CopaAutoV3Phase::ProbeDrain {
            let elapsed = now_us.saturating_sub(self.phase_start_us);
            if rate_bps > 0 && !app_limited {
                if elapsed >= (srtt_eff * 15) / 100 && elapsed <= (srtt_eff * 90) / 100 {
                    self.probe_obs_rate_sum += rate_bps;
                    self.probe_obs_rate_cnt += 1;
                }
                if rate_bps > self.probe_obs_max_rate {
                    self.probe_obs_max_rate = rate_bps;
                }
            }
            if dq_us > self.probe_obs_max_dq_us {
                self.probe_obs_max_dq_us = dq_us;
            }

            if now_us >= self.phase_deadline_us {
                let obs_rate = if self.probe_obs_rate_cnt > 0 {
                    self.probe_obs_rate_sum / u64::from(self.probe_obs_rate_cnt)
                } else {
                    self.probe_obs_max_rate
                };
                let rise_thresh = self.probe_dq_before_us + 4000u64.max(self.jitter_us);
                let queue_rose = self.probe_obs_max_dq_us > rise_thresh;
                let grew_cleanly = !queue_rose
                    && obs_rate.saturating_mul(100) >= self.probe_base_rate_bps.saturating_mul(114);

                self.last_probebw_us = Some(now_us);
                if grew_cleanly && self.probe_escalations < 4 {
                    self.probe_escalations += 1;
                    self.cwnd_q10 = ((self.saved_cwnd_q10 * 125) / 100 + (1u64 << 10)).clamp(
                        u64::from(COPA_V3_MIN_CWND_PKTS) << 10,
                        u64::from(COPA_V3_MAX_CWND_PKTS) << 10,
                    );
                    if self.jitter_us >= 1000 && self.delta_q20 > COPA_V3_DELTA_MIN_Q20 {
                        let nd = ((self.delta_q20 * 75) / 100)
                            .clamp(COPA_V3_DELTA_MIN_Q20, COPA_V3_DELTA_MAX_Q20);
                        self.delta_run_q20 = nd;
                        self.delta_q20 = nd;
                    }
                    self.bw_ewma_bps = obs_rate;
                    self.start_probe_bw(now_us, mss);
                    return (self.cwnd_q10 >> 10) as u32;
                }

                self.probe_escalations = 0;
                if obs_rate > 0 {
                    self.record_mu_sample(obs_rate);
                }
                self.phase = CopaAutoV3Phase::Cruise;
                self.phase_pacing_bps = 0;
                self.cwnd_q10 = self
                    .saved_cwnd_q10
                    .max(u64::from(COPA_V3_MIN_CWND_PKTS) << 10);
                self.diff_suppress_until_us = now_us + srtt_eff;
                self.cur_bin_valid = false;
                self.reset_velocity();
                self.reset_cycle(now_us);
            } else {
                return (self.cwnd_q10 >> 10) as u32;
            }
        }

        // Track 4-s sliding max cwnd for Hybrid j-jump guard
        self.recent_cwnd_max
            .update_max(4_000_000, now_us, self.cwnd_q10);

        // Verify base-RTT handover jumps (and Hybrid j-jumps) promptly before TCPCOOP locks in
        if !low_flight && !self.slow_start && self.base_rtt_us > 0 {
            let shift_thresh = 5000u64.max((self.base_rtt_us * 15) / 100);
            let at_min_cwnd = self.cwnd_q10 <= (u64::from(COPA_V3_MIN_CWND_PKTS + 1) << 10);
            let floor_shifted = (recent_min_us > self.base_rtt_us + shift_thresh.max(10_000))
                || (at_min_cwnd && standing_us > self.base_rtt_us + self.jitter_us + shift_thresh);

            if floor_shifted {
                let since = *self.base_shift_since_us.get_or_insert(now_us);
                if now_us >= since + 2 * srtt_eff
                    && self
                        .last_handover_probe_us
                        .is_none_or(|t| now_us >= t + 4_000_000)
                {
                    self.last_handover_probe_us = Some(now_us);
                    self.base_shift_since_us = None;
                    self.competitive = false;
                    self.start_probe_empty(now_us, mss, false);
                    return (self.cwnd_q10 >> 10) as u32;
                }
            } else {
                self.base_shift_since_us = None;
            }

            if self.cfg.variant == CopaAutoV3Variant::Hybrid
                && !fixed_j(&self.cfg)
                && self.first_empty_done
            {
                let rmax_cwnd = self.recent_cwnd_max.get();
                let shrunk = rmax_cwnd >= (25u64 << 10)
                    && self.cwnd_q10 * 100 < rmax_cwnd * 40
                    && self.cwnd_q10 <= (20u64 << 10);
                if shrunk {
                    let j_start = *self.j_jump_round_start_us.get_or_insert(now_us);
                    self.j_jump_dq_sum_us += dq_us;
                    self.j_jump_dq_cnt += 1;
                    if now_us >= j_start + srtt_eff && self.j_jump_dq_cnt > 0 {
                        let mean_dq = self.j_jump_dq_sum_us / u64::from(self.j_jump_dq_cnt);
                        self.j_jump_round_start_us = Some(now_us);
                        self.j_jump_dq_sum_us = 0;
                        self.j_jump_dq_cnt = 0;
                        if mean_dq > self.jitter_us + 4000u64.max(self.jitter_us / 2) {
                            self.j_jump_rounds += 1;
                            if self.j_jump_rounds >= 2
                                && self
                                    .last_handover_probe_us
                                    .is_none_or(|t| now_us >= t + 3_000_000)
                            {
                                self.last_handover_probe_us = Some(now_us);
                                self.j_jump_rounds = 0;
                                self.j_jump_round_start_us = None;
                                self.competitive = false;
                                self.start_probe_empty(now_us, mss, false);
                                return (self.cwnd_q10 >> 10) as u32;
                            }
                        } else {
                            self.j_jump_rounds = 0;
                        }
                    }
                } else {
                    self.j_jump_rounds = 0;
                    self.j_jump_round_start_us = None;
                    self.j_jump_dq_sum_us = 0;
                    self.j_jump_dq_cnt = 0;
                }
            }
        }

        // ==================== PHASE: CRUISE ====================
        if !self.competitive {
            if self.has_jitter && self.jitter_us >= 2500 && self.delta_run_q20 == 0 && mss > 0 {
                let bdp_pkts = if self.bw_ewma_bps > 0 {
                    div_u128_to_u64(
                        u128::from(self.bw_ewma_bps) * u128::from(self.base_rtt_us),
                        1_000_000,
                    ) / u64::from(mss)
                } else {
                    self.cwnd_q10 >> 10
                };
                if bdp_pkts >= 10 {
                    let sd = div_u128_to_u64(
                        u128::from(self.base_rtt_us + self.jitter_us) << 20,
                        bdp_pkts * self.jitter_us,
                    );
                    let sd_clamped = (sd.min(u64::from(COPA_V3_DELTA_MAX_Q20)) as u32)
                        .clamp(20_972, COPA_V3_DELTA_MAX_Q20);
                    if sd_clamped < self.delta_q20 {
                        self.delta_q20 = sd_clamped;
                    }
                }
            } else if self.delta_run_q20 > 0 {
                self.delta_q20 = self.delta_run_q20;
            }

            // Trigger PROBE_EMPTY? (initial or 15s aligned periodic)
            if !app_limited
                && !self.slow_start
                && let Some(loaded_since) = self.loaded_since_us
                && now_us >= loaded_since + (3 * srtt_us).max(200_000)
            {
                let severe_backlog = dq_us > (self.base_rtt_us * 2).max(50_000);
                if !fixed_j(&self.cfg) && !self.first_empty_done && !severe_backlog {
                    self.start_probe_empty(now_us, mss, false);
                    return (self.cwnd_q10 >> 10) as u32;
                }
                if self.first_empty_done && !severe_backlog {
                    let slot = now_us / COPA_V3_EMPTY_PERIOD_US;
                    let phase_us = now_us - slot * COPA_V3_EMPTY_PERIOD_US;
                    let fresh_slot = self.last_empty_slot.is_none_or(|s| s != slot);
                    let board_req = board.is_some_and(|b| b.is_requested(slot));
                    let passive_recent = self
                        .passive_j_at_us
                        .is_some_and(|t| now_us < t + 10_000_000);
                    let need_refresh = !fixed_j(&self.cfg)
                        || win_rtt_min_us
                            > self.base_rtt_us + 1500u64.max(self.base_rtt_us / 40);
                    if slot > 0
                        && fresh_slot
                        && phase_us < 500_000
                        && (board_req || (!passive_recent && need_refresh))
                    {
                        self.last_empty_slot = Some(slot);
                        if let Some(b) = board {
                            b.request(slot);
                        }
                        self.start_probe_empty(now_us, mss, true);
                        return (self.cwnd_q10 >> 10) as u32;
                    }
                }
            }

            // Scheme A / Hybrid: capacity-drop flush & ProbeBW triggers
            if (self.cfg.variant == CopaAutoV3Variant::ProbeBw
                || self.cfg.variant == CopaAutoV3Variant::Hybrid)
                && !low_flight
                && !self.slow_start
                && self.first_empty_done
            {
                let pkt_us = if self.mu_hat_bps > 0 && mss > 0 {
                    (u64::from(mss) * 1_000_000) / self.mu_hat_bps
                } else {
                    0
                };
                if self.mu_hat_bps > 0
                    && rate_bps > 0
                    && dq_us > self.jitter_us + 8000u64.max(2 * pkt_us)
                    && rate_bps.saturating_mul(100) < self.mu_hat_bps.saturating_mul(75)
                {
                    self.cap_drop_rate_sum += rate_bps;
                    self.cap_drop_rate_cnt += 1;
                    let round_start = *self.cap_drop_round_start_us.get_or_insert(now_us);
                    if now_us >= round_start + srtt_eff {
                        self.cap_drop_round_start_us = Some(now_us);
                        self.cap_drop_rounds += 1;
                        if self.cap_drop_rounds >= 2 && self.cap_drop_rate_cnt > 0 {
                            let drop_rate =
                                self.cap_drop_rate_sum / u64::from(self.cap_drop_rate_cnt);
                            self.mu_ring[0] = drop_rate;
                            self.mu_cnt = 1;
                            self.mu_head = 1;
                            self.mu_hat_bps = drop_rate;
                            self.cap_drop_rounds = 0;
                            self.cap_drop_rate_sum = 0;
                            self.cap_drop_rate_cnt = 0;
                        }
                    }
                } else {
                    self.cap_drop_rounds = 0;
                    self.cap_drop_rate_sum = 0;
                    self.cap_drop_rate_cnt = 0;
                    self.cap_drop_round_start_us = None;
                }

                if !app_limited {
                    if self.cfg.variant == CopaAutoV3Variant::ProbeBw {
                        let period = (40 * srtt_eff)
                            .clamp(COPA_V3_PROBE_MIN_GAP_US, COPA_V3_PROBE_MAX_GAP_US);
                        let first_due = self.last_probebw_us.is_none()
                            && self
                                .loaded_since_us
                                .is_some_and(|t| now_us >= t + (4 * srtt_eff).max(250_000));
                        let periodic_due = self
                            .last_probebw_us
                            .is_some_and(|t| now_us >= t + period);
                        let underutil_due = self.empty_q_streak >= 2
                            && self
                                .last_probebw_us
                                .is_none_or(|t| now_us >= t + 500_000);
                        if first_due || periodic_due || underutil_due {
                            self.probe_escalations = 0;
                            self.start_probe_bw(now_us, mss);
                            return (self.cwnd_q10 >> 10) as u32;
                        }
                    } else {
                        // Hybrid: ZERO periodic ProbeBW; strictly on-demand events
                        let cur_pkt_us = if self.bw_ewma_bps > 0 && mss > 0 {
                            (u64::from(mss) * 1_000_000) / self.bw_ewma_bps
                        } else {
                            0
                        };
                        let quiet_thresh = self.jitter_us + 1500u64.max(2 * cur_pkt_us);
                        let queue_quiet = dq_us <= quiet_thresh;
                        let mut trigger_probe = false;

                        if queue_quiet {
                            let round_start = *self.quiet_empty_round_us.get_or_insert(now_us);
                            if now_us >= round_start + srtt_eff {
                                self.quiet_empty_round_us = Some(now_us);
                                self.quiet_empty_rtts += 1;
                            }
                        } else {
                            self.quiet_empty_rtts = 0;
                            self.quiet_empty_round_us = None;
                        }

                        // Event 1: 1-RTT-gated idle wakeup
                        if self.idle_wakeup_pending {
                            match self.idle_wakeup_start_us {
                                None => self.idle_wakeup_start_us = Some(now_us),
                                Some(start) if now_us >= start + srtt_eff => {
                                    self.idle_wakeup_pending = false;
                                    if queue_quiet
                                        && self
                                            .last_probebw_us
                                            .is_none_or(|t| now_us >= t + 800_000)
                                    {
                                        trigger_probe = true;
                                    }
                                }
                                _ => {}
                            }
                        }

                        // Event 2: Cold-start initial ignition when queue is quiet & j >= 1 ms
                        if !trigger_probe
                            && self.last_probebw_us.is_none()
                            && queue_quiet
                            && self.jitter_us >= 1000
                            && self
                                .loaded_since_us
                                .is_some_and(|t| now_us >= t + (3 * srtt_eff).max(200_000))
                        {
                            trigger_probe = true;
                        }

                        // Event 3: Persistent under-utilization on jittery links or after drop
                        if !trigger_probe
                            && self.quiet_empty_rtts >= 4
                            && (self.jitter_us >= 1000
                                || (self.mu_hat_bps > 0
                                    && self.bw_ewma_bps.saturating_mul(100)
                                        < self.mu_hat_bps.saturating_mul(80)))
                            && self
                                .last_probebw_us
                                .is_none_or(|t| now_us >= t + 1_500_000)
                        {
                            trigger_probe = true;
                        }

                        if trigger_probe {
                            self.quiet_empty_rtts = 0;
                            self.probe_escalations = 0;
                            self.start_probe_bw(now_us, mss);
                            return (self.cwnd_q10 >> 10) as u32;
                        }
                    }
                }
            }

            // Scheme B / Hybrid: feed passive 10-ms queue-delay bins
            if (self.cfg.variant == CopaAutoV3Variant::Diffusion
                || self.cfg.variant == CopaAutoV3Variant::Hybrid)
                && !self.slow_start
            {
                if self
                    .diff_cwnd_ref_us
                    .is_none_or(|t| now_us >= t + srtt_eff)
                {
                    if self.diff_cwnd_ref_q10 > 0 {
                        let hi = self.cwnd_q10.max(self.diff_cwnd_ref_q10);
                        let lo = self.cwnd_q10.min(self.diff_cwnd_ref_q10);
                        if hi.saturating_mul(100) > lo.saturating_mul(125) {
                            self.diff_suppress_until_us = now_us + srtt_eff;
                            self.cur_bin_valid = false;
                        }
                    }
                    self.diff_cwnd_ref_q10 = self.cwnd_q10;
                    self.diff_cwnd_ref_us = Some(now_us);
                }
                if now_us >= self.diff_suppress_until_us {
                    let bidx = now_us / COPA_V3_DIFF_BIN_US;
                    let r_dq = raw_dq_us.min(10_000_000) as u32;
                    let pkt_us = if self.bw_ewma_bps > 0 && mss > 0 {
                        (u64::from(mss) * 1_000_000) / self.bw_ewma_bps
                    } else {
                        0
                    };
                    let busy_floor = 1000u64.max(2 * pkt_us);

                    if !self.cur_bin_valid {
                        self.cur_bin_idx = bidx;
                        self.cur_bin_min_raw_dq_us = r_dq;
                        self.cur_bin_valid = true;
                    } else if bidx == self.cur_bin_idx {
                        if r_dq < self.cur_bin_min_raw_dq_us {
                            self.cur_bin_min_raw_dq_us = r_dq;
                        }
                    } else {
                        self.diff_push_bin(
                            self.cur_bin_idx,
                            self.cur_bin_min_raw_dq_us,
                            busy_floor,
                        );
                        self.cur_bin_idx = bidx;
                        self.cur_bin_min_raw_dq_us = r_dq;
                    }
                }
            }

            // Outer-loop 4-RTT cruise sampling
            if !low_flight
                && !self.slow_start
                && self.first_empty_done
                && (!app_limited || dq_us > self.dq_target_us.max(self.jitter_us + 5000))
            {
                if self.cycle_rounds >= 1 && !self.cycle_dirty {
                    let raw_w = raw_dq_us.saturating_sub(self.jitter_us);
                    self.cycle_dq_sum_us += dq_us;
                    self.cycle_raw_w_sum_us += raw_w;
                    self.cycle_acks += 1;
                    if rate_bps > 0 {
                        self.cycle_rate_sum_bps += rate_bps;
                        self.cycle_rate_cnt += 1;
                    }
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
            // Competitive mode (TCPCOOP)
            let bloat_ceil = (3 * self.base_rtt_us).max(90_000);
            if self.delta_q20 < 52_429 && dq_us > bloat_ceil {
                if dq_us > (bloat_ceil * 3) / 2 {
                    self.delta_q20 = ((self.delta_q20 * 105) / 100).min(52_429);
                }
            } else {
                let inv_q10 = ((1u128 << 30) / u128::from(self.delta_q20.max(1))) as u64;
                let add_q10 = (u64::from(acked_pkts) << 20) / self.cwnd_q10.max(1024);
                let next_d = ((1u128 << 30) / u128::from((inv_q10 + add_q10).max(1))) as u32;
                self.delta_q20 = next_d.max(COPA_V3_DELTA_MIN_Q20);
            }
        }

        // ==================== Pure Copa Inner Loop ====================
        let increase = if dq_us == 0 {
            true
        } else {
            let denom = u64::from(self.delta_q20) * dq_us;
            let target_q10 = if denom > 0 {
                div_u128_to_u64(u128::from(standing_us) << 30, denom)
            } else {
                u64::from(COPA_V3_MAX_CWND_PKTS) << 10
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
            match self.last_rec_time_us {
                None => {
                    self.last_rec_time_us = Some(now_us);
                    self.last_rec_cwnd_q10 = self.cwnd_q10;
                }
                Some(last_rec) if now_us >= last_rec + srtt_us => {
                    let dir = if self.cwnd_q10 > self.last_rec_cwnd_q10 {
                        Direction::Up
                    } else {
                        Direction::Down
                    };
                    if dir != self.direction {
                        self.velocity = 1;
                        self.same_direction = 0;
                    } else {
                        self.same_direction += 1;
                        let thresh = if self.dq_target_us > 0
                            && dir == Direction::Up
                            && dq_us * 2 < self.dq_target_us
                        {
                            1
                        } else {
                            3
                        };
                        if self.same_direction >= thresh && self.velocity < (1 << 20) {
                            self.velocity <<= 1;
                        }
                    }
                    let cap = ((u128::from(self.delta_q20) * u128::from(self.cwnd_q10)) >> 30) as u64;
                    while self.velocity > 1 && u64::from(self.velocity) > cap {
                        self.velocity >>= 1;
                    }
                    self.direction = dir;
                    self.last_rec_time_us = Some(now_us);
                    self.last_rec_cwnd_q10 = self.cwnd_q10;
                }
                _ => {}
            }
        }

        if increase {
            self.ss_confirm_since_us = None;
            self.dec_round_start_us = None;
            if self.slow_start {
                self.cwnd_q10 += u64::from(acked_pkts) << 10;
            } else {
                let num = u64::from(acked_pkts) * u64::from(self.velocity);
                let denom = ((u128::from(self.delta_q20) * u128::from(self.cwnd_q10)) >> 20)
                    .max(1) as u64;
                self.cwnd_q10 += div_u128_to_u64(u128::from(num) << 20, denom);
            }
        } else {
            if self.slow_start {
                let jguard = (self.jitter_us + 4000).max((self.base_rtt_us / 4).min(10_000));
                if dq_us < jguard {
                    let since = *self.ss_confirm_since_us.get_or_insert(now_us);
                    if now_us < since + srtt_us.max(20_000) {
                        return (self.cwnd_q10 >> 10) as u32;
                    }
                }
                self.ss_confirm_since_us = None;
            }
            self.slow_start = false;
            let num = u64::from(acked_pkts) * u64::from(self.velocity);
            let denom =
                ((u128::from(self.delta_q20) * u128::from(self.cwnd_q10)) >> 20).max(1) as u64;
            let step_q10 = div_u128_to_u64(u128::from(num) << 20, denom);

            if self
                .dec_round_start_us
                .is_none_or(|t| now_us >= t + srtt_eff)
            {
                self.dec_round_start_us = Some(now_us);
                self.dec_round_floor_q10 =
                    (self.cwnd_q10 >> 1).max(u64::from(COPA_V3_MIN_CWND_PKTS) << 10);
            }
            if self.cwnd_q10 > step_q10 {
                self.cwnd_q10 -= step_q10;
            } else {
                self.cwnd_q10 = u64::from(COPA_V3_MIN_CWND_PKTS) << 10;
            }
            if self.cwnd_q10 < self.dec_round_floor_q10 {
                self.cwnd_q10 = self.dec_round_floor_q10;
            }
        }

        self.cwnd_q10 = self.cwnd_q10.clamp(
            u64::from(COPA_V3_MIN_CWND_PKTS) << 10,
            u64::from(COPA_V3_MAX_CWND_PKTS) << 10,
        );
        (self.cwnd_q10 >> 10) as u32
    }
}
