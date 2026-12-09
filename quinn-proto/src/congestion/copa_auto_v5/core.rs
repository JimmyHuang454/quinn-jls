//! Pure 64-bit integer control core of `copa-auto-v5`, ported 1:1 from `copa_auto_v5.h`.

use super::math::{copa_target_dq_us, int_sqrt64};

pub(super) const COPA_V5_MIN_CWND_PKTS: u32 = 4;
pub(super) const COPA_V5_MAX_CWND_PKTS: u32 = 1_000_000;
pub(super) const COPA_V5_MAX_JITTER_US: u64 = 25_000; // 25 ms cap on non-queue jitter floor j
pub(super) const COPA_V5_MIN_RTT_WIN_US: u64 = 10_000_000; // 10 s sliding min-RTT window
pub(super) const COPA_V5_PROBE_PERIOD_US: u64 = 10_000_000; // 10 s min gap between periodic PROBE_RTT

/// Operating phase of the `copa-auto-v5` state machine
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopaAutoV5Phase {
    /// Normal single-loop direct-delay AIMD with passive `k` and empty-pipe observation
    Cruise,
    /// Lightweight `PROBE_RTT` to refresh `(R0, j)` on loaded flows
    ProbeRtt,
}

#[derive(Debug, Clone, Copy, Default)]
struct MinMaxSample {
    t: u64,
    v: u64,
}

/// Kathleen Nichols 3-sample windowed min/max filter
#[derive(Debug, Clone, Copy, Default)]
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
        let sample = MinMaxSample { t, v };
        self.s = [sample; 3];
        self.init = true;
    }

    #[inline]
    fn subwin(&mut self, win: u64, t: u64, v: u64) {
        let dt = t.saturating_sub(self.s[0].t);

        if dt > win {
            self.s[0] = self.s[1];
            self.s[1] = self.s[2];
            self.s[2] = MinMaxSample { t, v };
            if t.saturating_sub(self.s[0].t) > win {
                self.s[0] = self.s[1];
                self.s[1] = self.s[2];
                self.s[2] = MinMaxSample { t, v };
            }
        } else if self.s[1].t == self.s[0].t && dt > win / 4 {
            let sample = MinMaxSample { t, v };
            self.s[1] = sample;
            self.s[2] = sample;
        } else if self.s[2].t == self.s[1].t && dt > win / 2 {
            self.s[2] = MinMaxSample { t, v };
        }
    }

    #[inline]
    pub(super) fn min(&mut self, win: u64, t: u64, v: u64) -> u64 {
        if !self.init || v <= self.s[0].v || t.saturating_sub(self.s[2].t) > win {
            self.reset(t, v);
            return v;
        }
        if v <= self.s[1].v {
            let sample = MinMaxSample { t, v };
            self.s[1] = sample;
            self.s[2] = sample;
        } else if v <= self.s[2].v {
            self.s[2] = MinMaxSample { t, v };
        }
        self.subwin(win, t, v);
        self.s[0].v
    }

    #[inline]
    pub(super) fn max(&mut self, win: u64, t: u64, v: u64) -> u64 {
        if !self.init || v >= self.s[0].v || t.saturating_sub(self.s[2].t) > win {
            self.reset(t, v);
            return v;
        }
        if v >= self.s[1].v {
            let sample = MinMaxSample { t, v };
            self.s[1] = sample;
            self.s[2] = sample;
        } else if v >= self.s[2].v {
            self.s[2] = MinMaxSample { t, v };
        }
        self.subwin(win, t, v);
        self.s[0].v
    }
}

/// Core configuration parameters for `copa-auto-v5`
#[derive(Debug, Clone, Copy)]
pub(super) struct CopaV5Cfg {
    /// `true`: `copa-auto-v5` (competitive mode ON); `false`: `copa-auto-v5-nc`
    pub(super) mode_switching: bool,
    /// `< 0`: auto `PROBE_RTT`; `>= 0`: fixed `j` [us]
    pub(super) jitter_us: i32,
    /// `500` = `0.50` power-optimal; `[10, 995]`
    pub(super) theta_milli: u32,
}

impl CopaV5Cfg {
    #[inline]
    fn fixed_j(&self) -> bool {
        self.jitter_us >= 0
    }

    #[inline]
    fn fixed_j_us(&self) -> u64 {
        if self.jitter_us > 0 {
            (self.jitter_us as u64).min(100_000)
        } else {
            0
        }
    }
}

/// Complete integer state of `copa-auto-v5`
#[derive(Debug, Clone)]
pub(super) struct CopaV5State {
    pub(super) cfg: CopaV5Cfg,

    // Single-loop window & pacing state
    pub(super) cwnd_q10: u64, // packets << 10
    pub(super) slow_start: bool,
    pub(super) ss_over_since_us: u64,
    pub(super) ss_over_acks: u32,
    pub(super) velocity: u32,
    pub(super) up_rtts: u32,
    pub(super) vel_round_start_us: u64,
    pub(super) dec_round_start_us: u64,
    pub(super) dec_round_floor_q10: u64,
    pub(super) last_md_us: u64,

    // RTT & rate observers
    pub(super) win_rtt_min: MinMax,
    pub(super) recent_rtt_min: MinMax,
    pub(super) rtt_standing: MinMax,
    pub(super) rtt_max: MinMax,
    pub(super) recent_cwnd_max: MinMax,
    pub(super) base_rtt_us: u64, // R0 [us]
    pub(super) standing_us: u64,
    pub(super) srtt_us: u64,
    pub(super) dq_us: u64, // standing_us - base_rtt_us
    pub(super) last_time_us: u64,
    pub(super) loaded_since_us: u64,
    pub(super) last_loaded_ack_us: u64,
    pub(super) last_ack_app_limited: bool,
    pub(super) bw_ewma_bps: u64,
    pub(super) recent_deliv_bps: u64,
    pub(super) peak_bdp_q10: u64,
    pub(super) last_mss: u32,

    // Module 2: Zero-array 2-bin triangle-gated L2 CV^2 fading estimator
    pub(super) bin_start_us: u64,
    pub(super) bin_bytes: u64,
    pub(super) bin_dirty: bool,
    pub(super) bin_min_dq_us: u64,
    pub(super) prev_r_bps: u64,
    pub(super) prev_dt_us: u64,
    pub(super) has_pair: bool,
    pub(super) prev_block_bps: u64,
    pub(super) d_bar_q10: i64, // EWMA of signed relative block step d_n in Q10
    pub(super) mad_q10: u64,   // EWMA of |d_n| in Q10
    pub(super) d_sq_q20: u64,  // EWMA of d_n^2 in Q20 (distribution-free L2 energy)
    pub(super) k_suppress_until_us: u64,
    pub(super) k_us: u64,         // estimated k = (dt / 2) * CV^2_hat [us]
    pub(super) w_opt_us: u64,     // closed-form optimal queue margin [us]
    pub(super) dq_target_us: u64, // active target d_target(W) [us]

    // Module 3: Passive low-flight observer + unified 2-RTT PROBE_RTT
    pub(super) jitter_us: u64, // j [us]
    pub(super) has_jitter: bool,
    pub(super) low_win_start_us: u64,
    pub(super) low_min_us: u64,
    pub(super) low_samples: u32,
    pub(super) j_round_start_us: u64,
    pub(super) j_round_max_dq_us: u64,
    pub(super) low_j_streak: u32,
    pub(super) low_j_sum_us: u64,

    pub(super) in_probe: bool,
    pub(super) probe_is_anomaly: bool,
    pub(super) probe_start_us: u64,
    pub(super) probe_deadline_us: u64,
    pub(super) probe_saved_cwnd_q10: u64,
    pub(super) probe_ref_bw_bps: u64,
    pub(super) probe_pacing_bps: u64,
    pub(super) probe_min_rtt_us: u64,
    pub(super) probe_prev_cum_min_us: u64,
    pub(super) probe_first_round_min_us: u64,
    pub(super) probe_prev_round_min_us: u64,
    pub(super) probe_round_min_us: u64,
    pub(super) probe_round_start_us: u64,
    pub(super) probe_rounds: u32,
    pub(super) probe_flat_rounds: u32,
    pub(super) probe_no_drop_rounds: u32,
    pub(super) probe_stand_sum_us: u64,
    pub(super) probe_stand_sq_sum: u64,
    pub(super) probe_last_sample_us: u64,
    pub(super) probe_stand_cnt: u32,
    pub(super) last_probe_us: u64,
    pub(super) shift_since_us: u64,
    pub(super) shrunk_round_start_us: u64,
    pub(super) shrunk_rounds: u32,
    pub(super) anomaly_backoff: u8,

    // Opt-in delay-triggered competitive mode (copa-auto-v5 only)
    pub(super) competitive: bool,
    pub(super) last_nearly_empty_us: u64,
    pub(super) last_comp_loss_us: u64,
}

impl CopaV5State {
    pub(super) fn new(mut cfg: CopaV5Cfg, now_us: u64, init_cwnd_pkts: u32) -> Self {
        let cwnd = init_cwnd_pkts.max(COPA_V5_MIN_CWND_PKTS);
        if cfg.theta_milli < 10 || cfg.theta_milli > 995 {
            cfg.theta_milli = 500;
        }
        let has_jitter = cfg.fixed_j();
        let jitter_us = if has_jitter { cfg.fixed_j_us() } else { 0 };

        Self {
            cfg,
            cwnd_q10: u64::from(cwnd) << 10,
            slow_start: true,
            ss_over_since_us: 0,
            ss_over_acks: 0,
            velocity: 1,
            up_rtts: 0,
            vel_round_start_us: 0,
            dec_round_start_us: 0,
            dec_round_floor_q10: 0,
            last_md_us: 0,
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
            bin_start_us: 0,
            bin_bytes: 0,
            bin_dirty: false,
            bin_min_dq_us: 0,
            prev_r_bps: 0,
            prev_dt_us: 0,
            has_pair: false,
            prev_block_bps: 0,
            d_bar_q10: 0,
            mad_q10: 0,
            d_sq_q20: 0,
            k_suppress_until_us: 0,
            k_us: 0,
            w_opt_us: 0,
            dq_target_us: 0,
            jitter_us,
            has_jitter,
            low_win_start_us: 0,
            low_min_us: 0,
            low_samples: 0,
            j_round_start_us: 0,
            j_round_max_dq_us: 0,
            low_j_streak: 0,
            low_j_sum_us: 0,
            in_probe: false,
            probe_is_anomaly: false,
            probe_start_us: 0,
            probe_deadline_us: 0,
            probe_saved_cwnd_q10: 0,
            probe_ref_bw_bps: 0,
            probe_pacing_bps: 0,
            probe_min_rtt_us: 0,
            probe_prev_cum_min_us: 0,
            probe_first_round_min_us: 0,
            probe_prev_round_min_us: 0,
            probe_round_min_us: 0,
            probe_round_start_us: 0,
            probe_rounds: 0,
            probe_flat_rounds: 0,
            probe_no_drop_rounds: 0,
            probe_stand_sum_us: 0,
            probe_stand_sq_sum: 0,
            probe_last_sample_us: 0,
            probe_stand_cnt: 0,
            last_probe_us: 0,
            shift_since_us: 0,
            shrunk_round_start_us: 0,
            shrunk_rounds: 0,
            anomaly_backoff: 0,
            competitive: false,
            last_nearly_empty_us: now_us,
            last_comp_loss_us: 0,
        }
    }

    #[inline]
    pub(super) fn phase(&self) -> CopaAutoV5Phase {
        if self.in_probe {
            CopaAutoV5Phase::ProbeRtt
        } else {
            CopaAutoV5Phase::Cruise
        }
    }

    #[inline]
    fn reset_velocity(&mut self) {
        self.velocity = 1;
        self.up_rtts = 0;
        self.vel_round_start_us = 0;
    }

    #[inline]
    fn reset_k_bin(&mut self) {
        self.bin_start_us = 0;
        self.bin_bytes = 0;
        self.bin_dirty = false;
        self.bin_min_dq_us = 0;
        self.has_pair = false;
        self.prev_block_bps = 0;
    }

    /// Reference packet serialization time [us] (peak-anchored so starved cwnd won't inflate it)
    #[inline]
    fn pkt_us(&self, mss: u32) -> u64 {
        let mut bw = self.bw_ewma_bps.max(self.recent_deliv_bps);

        if self.peak_bdp_q10 > 0 && self.base_rtt_us > 0 && mss > 0 {
            let peak_bytes = (u128::from(self.peak_bdp_q10) * u128::from(mss)) >> 10;
            let peak_bw = ((peak_bytes * 1_000_000) / u128::from(self.base_rtt_us)) as u64;
            if peak_bw / 4 > bw {
                bw = peak_bw / 4;
            }
        }
        if bw == 0 || mss == 0 {
            return 0;
        }
        ((u64::from(mss) * 1_000_000) / bw).min(30_000)
    }

    /// Compute active single-loop target queueing delay `d_target(W)` [us]
    #[inline]
    pub(super) fn compute_target_dq(&self, mss: u32) -> u64 {
        let base = self.base_rtt_us;
        let j = self.jitter_us;
        let pkt_us = self.pkt_us(mss);
        let alpha_us = (base / 4).clamp(2000, 40_000);
        let cwnd_pkts = (self.cwnd_q10 >> 10).max(1);
        let sqrt_w_q4 = int_sqrt64(cwnd_pkts << 8).max(16);
        let mut d_fair_us = (alpha_us << 4) / sqrt_w_q4;
        let floor_us = (2 * pkt_us).max(j / 4);

        if d_fair_us < floor_us {
            d_fair_us = floor_us;
        }
        j + self.w_opt_us + d_fair_us
    }

    /// Pacing rate in bytes/s (`0` if not yet initialized)
    #[inline]
    pub(super) fn pacing_rate_bps(&self, mss: u32) -> u64 {
        let stand = self.standing_us;
        let cwnd_bytes = (u128::from(self.cwnd_q10) * u128::from(mss)) >> 10;

        if self.in_probe && self.probe_pacing_bps > 0 {
            return self.probe_pacing_bps;
        }
        if stand == 0 {
            return 0;
        }
        // Standard 2.0x Copa pacing: cwnd bounds in-flight bytes while bursts avoid pacing lag
        ((cwnd_bytes * 2_000_000) / u128::from(stand)) as u64
    }

    /// Commit confirmed upward `R0` transition (e.g. LEO / cellular handover)
    #[inline]
    fn commit_base_rtt(&mut self, now_us: u64, new_base: u64) {
        self.base_rtt_us = new_base;
        self.win_rtt_min.reset(now_us, new_base);
        self.recent_rtt_min.reset(now_us, new_base);
        self.competitive = false;
        self.last_nearly_empty_us = now_us;
        self.shift_since_us = 0;
        self.shrunk_rounds = 0;
        self.anomaly_backoff = 0;
        self.d_bar_q10 = 0;
        self.mad_q10 = 0;
        self.d_sq_q20 = 0;
        self.k_us = 0;
        self.w_opt_us = 0;
        self.reset_k_bin();
    }

    /// Module 2: Zero-array 2-bin triangle-gated L2 `CV^2` fading estimator.
    /// Feed one clean bin rate `r_bps` over duration `dt_us`.
    pub(super) fn feed_k_bin(&mut self, r_bps: u64, dt_us: u64, _mss: u32) {
        if !self.has_pair {
            self.prev_r_bps = r_bps;
            self.prev_dt_us = dt_us;
            self.has_pair = true;
            return;
        }

        let block_bps = (u128::from(self.prev_r_bps) + u128::from(r_bps)) as u64 >> 1;
        let avg_dt_us = (u128::from(self.prev_dt_us) + u128::from(dt_us)) as u64 >> 1;

        self.has_pair = false;
        if self.prev_block_bps > 0 && block_bps > 0 {
            let sum_bps = u128::from(block_bps) + u128::from(self.prev_block_bps);
            let diff_bps = i128::from(block_bps) - i128::from(self.prev_block_bps);
            let d_q10 = ((diff_bps * 2048) / (sum_bps as i128)).clamp(-1024, 1024) as i64;
            let abs_d = d_q10.unsigned_abs();

            // Triangle-gated L2 squared coefficient of variation (CV^2) estimator:
            //   d_bar = EWMA(d_n),  M = EWMA(|d_n|),  S = EWMA(d_n^2) (gamma = 1/8).
            //   Purity psi = (M - |d_bar|)^+ / M = osc / M in [0, 1].
            //   CV^2_hat = c_gamma * psi^2 * min(S, 3 * M^2),
            //     where c_gamma = (1 - 1/sqrt(120))^{-2} ~= 121/100 (analytical telescoping factor)
            //     and the Cauchy-Schwarz kurtosis cap 3*M^2 blocks isolated-step+noise leakage
            //     while staying inactive for square-wave (1.0), uniform (1.33), Gaussian (1.57),
            //     and Laplace (2.0) fading distributions.
            //   k_hat = (dt_eff / 2) * CV^2_hat.
            self.d_bar_q10 = (7 * self.d_bar_q10 + d_q10) / 8;
            self.mad_q10 = (7 * self.mad_q10 + abs_d) >> 3;
            self.d_sq_q20 = (7 * self.d_sq_q20 + abs_d * abs_d) >> 3;
            let abs_bar = self.d_bar_q10.unsigned_abs();
            let osc_q10 = self.mad_q10.saturating_sub(abs_bar);

            let mut k_us = 0u64;
            if self.mad_q10 > 0 && osc_q10 > 0 {
                let m2 = self.mad_q10 * self.mad_q10;
                let s_cap = self.d_sq_q20.min(3 * m2);
                let cv2_q20 = (osc_q10 * osc_q10 * s_cap * 121) / (m2 * 100);
                let dt_eff = avg_dt_us.min(150_000);
                k_us = ((dt_eff * cv2_q20) >> 21).min(1_000_000);
            }

            if osc_q10 < 70 || k_us < 50 {
                self.k_us = 0;
                self.w_opt_us = 0;
            } else {
                let r0_eff = self.base_rtt_us + self.jitter_us;
                let w_opt = copa_target_dq_us(0, k_us, r0_eff, self.cfg.theta_milli);
                self.k_us = k_us;
                self.w_opt_us = w_opt.min(self.base_rtt_us.max(1000));
            }
        }
        self.prev_block_bps = block_bps;
    }

    /// Loss handler: default mode is 100% loss-insensitive except RTO persistent congestion
    pub(super) fn on_loss(&mut self, now_us: u64, persistent: bool) {
        if persistent {
            self.in_probe = false;
            self.probe_pacing_bps = 0;
            self.competitive = false;
            self.last_nearly_empty_us = now_us;
            self.cwnd_q10 = u64::from(COPA_V5_MIN_CWND_PKTS) << 10;
            self.slow_start = true;
            self.ss_over_since_us = 0;
            self.ss_over_acks = 0;
            self.loaded_since_us = 0;
            self.peak_bdp_q10 = 0;
            self.dec_round_start_us = 0;
            self.last_md_us = 0;
            self.reset_velocity();
            self.reset_k_bin();
            return;
        }

        if !self.competitive {
            return;
        }

        // Competitive mode: CUBIC-friendly 0.7x backoff, at most once per SRTT
        if self.last_comp_loss_us > 0
            && now_us < self.last_comp_loss_us.saturating_add(self.srtt_us)
        {
            return;
        }
        self.cwnd_q10 =
            ((self.cwnd_q10 * 7) / 10).max(u64::from(COPA_V5_MIN_CWND_PKTS) << 10);
        self.last_comp_loss_us = now_us;
        self.reset_velocity();
    }

    /// Passive empty-pipe observer on low-flight / app-limited ACKs (zero probe tax)
    fn observe_empty(&mut self, now_us: u64, rtt_us: u64, low_flight: bool) {
        let base = self.base_rtt_us;
        if base == 0 {
            return;
        }
        let span = (base / 2).max(1000);
        if !low_flight
            || self.low_samples == 0
            || now_us > self.low_win_start_us.saturating_add(2 * span)
        {
            self.low_samples = 0;
            self.low_win_start_us = now_us;
            self.low_min_us = rtt_us;
        }
        if !low_flight {
            return;
        }

        self.low_min_us = self.low_min_us.min(rtt_us);
        self.low_samples += 1;
        if self.low_samples < 2 || now_us < self.low_win_start_us.saturating_add(span) {
            return;
        }
        self.low_samples = 0;

        if self.cfg.fixed_j() {
            return;
        }

        if self.low_min_us <= base + COPA_V5_MAX_JITTER_US + 5000 {
            let j = self
                .low_min_us
                .saturating_sub(base)
                .min(COPA_V5_MAX_JITTER_US);
            self.jitter_us = if self.has_jitter {
                (3 * self.jitter_us + j) / 4
            } else {
                j
            };
            self.has_jitter = true;
            self.low_j_streak = 0;
            self.low_j_sum_us = 0;
        }
    }

    /// Module 3: Unified lightweight 2-RTT `PROBE_RTT`
    pub(super) fn start_probe_rtt(&mut self, now_us: u64, mss: u32, anomaly: bool) {
        let srtt = self.srtt_us.max(10_000);
        let base = if self.base_rtt_us > 0 {
            self.base_rtt_us
        } else {
            srtt
        };
        let cwnd_bytes = (u128::from(self.cwnd_q10) * u128::from(mss)) >> 10;
        let cwnd_rate = ((cwnd_bytes * 1_000_000) / u128::from(self.standing_us.max(base))) as u64;
        let mut tight_bw = self.bw_ewma_bps;

        if self.recent_deliv_bps > 0 && (tight_bw == 0 || self.recent_deliv_bps < tight_bw) {
            tight_bw = self.recent_deliv_bps;
        }
        let ref_bw = if tight_bw > 0 {
            tight_bw.min((cwnd_rate * 3) / 2)
        } else {
            cwnd_rate
        };
        let min_rate =
            (u64::from(COPA_V5_MIN_CWND_PKTS) * u64::from(mss) * 1_000_000) / srtt;
        let max_dur = if anomaly {
            (5 * srtt).clamp(600_000, 2_400_000)
        } else {
            (4 * srtt).clamp(300_000, 1_000_000)
        };
        let dur = (4 * srtt).clamp(150_000, max_dur);

        self.in_probe = true;
        self.probe_is_anomaly = anomaly;
        self.probe_start_us = now_us;
        self.probe_deadline_us = now_us.saturating_add(dur);
        self.probe_saved_cwnd_q10 = self.cwnd_q10;
        self.probe_ref_bw_bps = ref_bw;
        self.probe_pacing_bps = ((ref_bw * 75) / 100).max(min_rate);

        self.probe_min_rtt_us = 0;
        self.probe_prev_cum_min_us = 0;
        self.probe_first_round_min_us = 0;
        self.probe_prev_round_min_us = 0;
        self.probe_round_min_us = 0;
        self.probe_round_start_us = now_us;
        self.probe_rounds = 0;
        self.probe_flat_rounds = 0;
        self.probe_no_drop_rounds = 0;
        self.probe_stand_sum_us = 0;
        self.probe_stand_sq_sum = 0;
        self.probe_last_sample_us = 0;
        self.probe_stand_cnt = 0;
        self.last_probe_us = now_us;
    }

    fn finish_probe_rtt(&mut self, now_us: u64) {
        let base = self.base_rtt_us;
        let win_min_us = self.win_rtt_min.get();
        let latest_round_min = if self.probe_round_min_us > self.probe_prev_round_min_us
            && self.probe_prev_round_min_us > self.probe_first_round_min_us
        {
            self.probe_round_min_us
        } else if self.probe_prev_round_min_us > 0 {
            self.probe_prev_round_min_us
        } else {
            self.probe_round_min_us
        };
        let queue_growing = self.probe_saved_cwnd_q10 > (8 << 10)
            && base > 0
            && self.probe_first_round_min_us > 0
            && latest_round_min
                > self.probe_first_round_min_us
                    + 5000u64.max(self.probe_first_round_min_us / 8);
        let mut base_rose = false;
        let mut j_lifted = false;

        if !queue_growing && base > 0 && self.probe_min_rtt_us > 0 {
            let pkt_us = self.pkt_us(self.last_mss);
            let rose_thresh = 5000u64.max((base * 15) / 100).max(3 * pkt_us);
            let stuck_thresh = 10_000u64.max(base / 4).max(3 * pkt_us);
            let flat_rose =
                self.probe_flat_rounds >= 2 && self.probe_min_rtt_us > base + rose_thresh;
            let stuck_rose = self.probe_no_drop_rounds >= 2
                && self.probe_saved_cwnd_q10 <= (6 << 10)
                && self.probe_min_rtt_us > base + stuck_thresh;
            let win_rose = self.probe_is_anomaly
                && self.probe_rounds >= 2
                && win_min_us > base + rose_thresh
                && self.probe_min_rtt_us > base + rose_thresh;
            if flat_rose || stuck_rose || win_rose {
                let lifted = if !flat_rose && !stuck_rose && win_rose {
                    win_min_us.min(self.probe_min_rtt_us)
                } else {
                    self.probe_min_rtt_us
                };
                self.commit_base_rtt(now_us, lifted);
                base_rose = true;
            } else if self.probe_min_rtt_us < base {
                self.base_rtt_us = self.probe_min_rtt_us;
            }
        }

        if !queue_growing && !base_rose && !self.cfg.fixed_j() && self.probe_stand_cnt >= 2 {
            let cur_base = self.base_rtt_us;
            let old_j = self.jitter_us;
            // 1-sigma upper envelope (mean + std) of empty-pipe dq_us: 0 on wired, covers jitter peaks
            let mean_j = self.probe_stand_sum_us / u64::from(self.probe_stand_cnt);
            let mean_sq = (mean_j >> 4) * (mean_j >> 4);
            let avg_sq = self.probe_stand_sq_sum / u64::from(self.probe_stand_cnt);
            let std_j = if avg_sq > mean_sq {
                int_sqrt64(avg_sq - mean_sq) << 4
            } else {
                0
            };
            let raw_j = mean_j + std_j;
            let pace_gap_us = if self.probe_pacing_bps > 0 && self.last_mss > 0 {
                ((u64::from(self.last_mss) * 1_000_000) / self.probe_pacing_bps).min(40_000)
            } else {
                0
            };
            let floor_excess = self.probe_min_rtt_us.saturating_sub(cur_base);
            let delack_bias = pace_gap_us.min(floor_excess);
            let mut meas_j = raw_j.saturating_sub(delack_bias);

            let j_cap = COPA_V5_MAX_JITTER_US.min((cur_base * 2).max(10_000));
            meas_j = meas_j.min(j_cap);
            if !self.has_jitter
                || (self.probe_is_anomaly && meas_j > old_j + 1500)
                || (meas_j <= 500 && old_j >= 1500)
            {
                self.jitter_us = meas_j;
            } else {
                self.jitter_us = (old_j + meas_j) >> 1;
            }

            if self.jitter_us > old_j + 1500 {
                j_lifted = true;
            }
            self.has_jitter = true;
            self.low_j_streak = 0;
            self.low_j_sum_us = 0;
        }

        if base_rose || j_lifted {
            self.anomaly_backoff = 0;
        } else if self.probe_is_anomaly && self.anomaly_backoff < 4 {
            self.anomaly_backoff += 1;
        }

        // Restore cwnd smoothly (if R0 or j just rose after starvation, recover toward BDP)
        let mut restore_q10 = self.probe_saved_cwnd_q10;
        let ref_bw = self
            .probe_ref_bw_bps
            .max(self.bw_ewma_bps.max(self.recent_deliv_bps));

        if (base_rose || j_lifted) && self.recent_cwnd_max.get() > restore_q10 {
            restore_q10 = self.recent_cwnd_max.get();
        }
        if ref_bw > 0 && self.last_mss > 0 && self.base_rtt_us > 0 {
            let tgt_rtt = self.base_rtt_us
                + self
                    .compute_target_dq(self.last_mss)
                    .max(self.jitter_us + 2000);
            let bdp_bytes = (u128::from(ref_bw) * u128::from(tgt_rtt)) / 1_000_000;
            let bdp_q10 = ((bdp_bytes << 10) / u128::from(self.last_mss)) as u64;
            let cap_q10 = (bdp_q10 * 105) / 100 + (2 << 10);
            if cap_q10 < restore_q10 {
                restore_q10 = cap_q10;
            }
        }
        self.cwnd_q10 = restore_q10.max(u64::from(COPA_V5_MIN_CWND_PKTS) << 10);
        // Re-enter slow start if jitter discovery broke starvation at small cwnd
        if j_lifted && self.cwnd_q10 <= (24 << 10) {
            self.slow_start = true;
            self.ss_over_since_us = 0;
            self.ss_over_acks = 0;
        }

        self.in_probe = false;
        self.probe_pacing_bps = 0;
        self.last_nearly_empty_us = now_us;
        self.dec_round_start_us = 0;
        self.last_md_us = 0;
        self.shrunk_rounds = 0;
        self.k_suppress_until_us = now_us.saturating_add((2 * self.srtt_us).max(40_000));
        self.reset_k_bin();
        self.reset_velocity();
    }

    /// Optional delay-only competitive mode check (enabled for `copa-auto-v5`, off for `-nc`)
    fn update_mode(&mut self, now_us: u64, recent_min_us: u64) {
        if !self.cfg.mode_switching {
            return;
        }

        let base = self.base_rtt_us;
        let rtt_max_us = self.rtt_max.get();
        let shift_thresh = 5000u64.max((base * 15) / 100);
        let floor_shifted = base > 0
            && recent_min_us > base + shift_thresh.max(10_000)
            && self.anomaly_backoff == 0
            && (self.last_probe_us == 0
                || now_us >= self.last_probe_us.saturating_add(4_000_000));
        let eff_dq = self.dq_us.saturating_sub(self.jitter_us);
        let eff_span = rtt_max_us.saturating_sub(base.saturating_add(self.jitter_us));
        let tgt_margin = self.dq_target_us.saturating_sub(self.jitter_us);

        if self.in_probe || self.slow_start || floor_shifted || self.last_ack_app_limited {
            self.last_nearly_empty_us = now_us;
            return;
        }

        let nearly_empty =
            eff_dq <= (2 * tgt_margin).max(15_000) || eff_dq <= eff_span / 2 + 1000;
        if nearly_empty {
            self.last_nearly_empty_us = now_us;
        }

        self.competitive = now_us.saturating_sub(self.last_nearly_empty_us) > 10 * self.srtt_us;
    }

    /// Main per-ACK congestion control step.
    /// Returns updated congestion window in packets.
    pub(super) fn on_ack(
        &mut self,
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

        // Immediate downward R0 update
        if self.base_rtt_us == 0 || rtt_sample_us < self.base_rtt_us {
            if self.base_rtt_us > 0 && rtt_sample_us + 3000 < self.base_rtt_us {
                self.anomaly_backoff = 0;
            }
            self.base_rtt_us = rtt_sample_us;
        }

        // Idle pause handling: preserve learned (R0, j, mad) across short HTTP/2/app gaps
        if prev_time > 0
            && now_us > prev_time
            && (now_us - prev_time) >= (4 * srtt_eff).max(300_000)
        {
            let gap_us = now_us - prev_time;

            self.in_probe = false;
            self.probe_pacing_bps = 0;
            self.loaded_since_us = 0;
            self.competitive = false;
            self.last_nearly_empty_us = now_us;
            self.dec_round_start_us = 0;
            self.reset_k_bin();
            if gap_us > 2_000_000 {
                self.mad_q10 = (self.mad_q10 * 3) >> 2;
                self.d_bar_q10 = (self.d_bar_q10 * 3) / 4;
                self.d_sq_q20 = (self.d_sq_q20 * 9) >> 4;
            }
            if self.last_ack_app_limited {
                let mut decayed = self.peak_bdp_q10;
                if gap_us > 1_000_000 {
                    decayed = (decayed * 7) / 10;
                }
                self.peak_bdp_q10 = decayed;
                if decayed / 2 > self.cwnd_q10 {
                    self.cwnd_q10 = (10u64 << 10)
                        .max(decayed / 2)
                        .min(u64::from(COPA_V5_MAX_CWND_PKTS) << 10);
                }
                if decayed == 0 || self.cwnd_q10 < (decayed * 3) / 4 {
                    self.slow_start = true;
                    self.ss_over_since_us = 0;
                    self.ss_over_acks = 0;
                }
                self.reset_velocity();
            }
        }

        // Track continuous loaded state (only app-limited or long idle resets it, not radio pauses)
        if app_limited {
            self.loaded_since_us = 0;
        } else {
            self.last_loaded_ack_us = now_us;
            if self.loaded_since_us == 0 {
                self.loaded_since_us = now_us;
            }
        }
        self.last_ack_app_limited = app_limited;

        // Passive empty-pipe observer
        self.observe_empty(
            now_us,
            rtt_sample_us,
            low_flight && !self.in_probe && !self.competitive && srtt_us <= 4 * rtt_sample_us,
        );

        // Update RTT filters
        let win_rtt_min_us = self
            .win_rtt_min
            .min(COPA_V5_MIN_RTT_WIN_US, now_us, rtt_sample_us);
        let recent_min_us = self.recent_rtt_min.min(
            (8 * srtt_eff).clamp(600_000, 1_500_000),
            now_us,
            rtt_sample_us,
        );
        let standing_us = self.rtt_standing.min(
            (srtt_us / 2).clamp(2000, self.base_rtt_us.max(40_000)),
            now_us,
            rtt_sample_us,
        );
        self.rtt_max
            .max((4 * srtt_us).max(40_000), now_us, rtt_sample_us);
        self.standing_us = standing_us;
        let dq_us = standing_us.saturating_sub(self.base_rtt_us);
        self.dq_us = dq_us;

        // Downward-j self-correction: 4 full RTTs whose peak dq stays < 70% of j -> pull j down
        if !self.cfg.fixed_j() && self.has_jitter && self.jitter_us > 0 && !self.in_probe {
            if self.j_round_start_us == 0 {
                self.j_round_start_us = now_us;
                self.j_round_max_dq_us = dq_us;
            } else {
                if dq_us > self.j_round_max_dq_us {
                    self.j_round_max_dq_us = dq_us;
                }
                if now_us >= self.j_round_start_us.saturating_add(srtt_eff) {
                    if self.j_round_max_dq_us * 100 < self.jitter_us * 70 {
                        self.low_j_sum_us += self.j_round_max_dq_us;
                        self.low_j_streak += 1;
                        if self.low_j_streak >= 4 {
                            let mean_low = self.low_j_sum_us / u64::from(self.low_j_streak);
                            self.jitter_us = (self.jitter_us + mean_low) >> 1;
                            self.low_j_streak = 0;
                            self.low_j_sum_us = 0;
                        }
                    } else {
                        self.low_j_streak = 0;
                        self.low_j_sum_us = 0;
                    }
                    self.j_round_start_us = now_us;
                    self.j_round_max_dq_us = dq_us;
                }
            }
        }

        // Delivery-rate tracking
        if rate_bps > 0 {
            if !app_limited || rate_bps > self.recent_deliv_bps {
                self.recent_deliv_bps = if self.recent_deliv_bps > 0 {
                    (self.recent_deliv_bps + rate_bps) >> 1
                } else {
                    rate_bps
                };
            }
            if !app_limited || rate_bps > self.bw_ewma_bps {
                self.bw_ewma_bps = if self.bw_ewma_bps > 0 {
                    (7 * self.bw_ewma_bps + rate_bps) >> 3
                } else {
                    rate_bps
                };
                if mss > 0 && self.base_rtt_us > 0 {
                    let bdp_bytes =
                        (u128::from(self.bw_ewma_bps) * u128::from(self.base_rtt_us)) / 1_000_000;
                    let bdp_q10 = ((bdp_bytes << 10) / u128::from(mss)) as u64;
                    if bdp_q10 > self.peak_bdp_q10 {
                        self.peak_bdp_q10 = bdp_q10;
                    }
                }
            }
        }

        let mut target_us = self.compute_target_dq(mss);
        self.dq_target_us = target_us;

        // ==================== PHASE: PROBE_RTT ====================
        if self.in_probe {
            let elapsed = now_us.saturating_sub(self.probe_start_us);

            // Adapt probe pacing down if link capacity drops during probe
            if !app_limited
                && rate_bps > 0
                && elapsed >= srtt_eff / 2
                && self.recent_deliv_bps > 0
                && self.recent_deliv_bps < (self.probe_pacing_bps * 85) / 100
                && self.recent_deliv_bps < self.probe_ref_bw_bps
            {
                let min_rate =
                    (u64::from(COPA_V5_MIN_CWND_PKTS) * u64::from(mss) * 1_000_000) / srtt_eff;
                self.probe_ref_bw_bps = self.recent_deliv_bps;
                self.probe_pacing_bps = ((self.probe_ref_bw_bps * 75) / 100).max(min_rate);
            }

            if self.probe_min_rtt_us == 0 || rtt_sample_us < self.probe_min_rtt_us {
                self.probe_min_rtt_us = rtt_sample_us;
            }
            if self.probe_round_min_us == 0 || rtt_sample_us < self.probe_round_min_us {
                self.probe_round_min_us = rtt_sample_us;
            }

            if now_us >= self.probe_round_start_us.saturating_add(srtt_eff) {
                if self.probe_round_min_us > 0 {
                    self.probe_rounds += 1;
                    if self.probe_first_round_min_us == 0 {
                        self.probe_first_round_min_us = self.probe_round_min_us;
                    }
                    if self.probe_prev_cum_min_us > 0 {
                        let ctol = 1000u64.max(self.probe_min_rtt_us / 40);
                        if self.probe_min_rtt_us + ctol >= self.probe_prev_cum_min_us {
                            self.probe_no_drop_rounds += 1;
                        } else {
                            self.probe_no_drop_rounds = 0;
                        }
                    }
                    self.probe_prev_cum_min_us = self.probe_min_rtt_us;
                    if self.probe_prev_round_min_us > 0 {
                        let diff = self
                            .probe_prev_round_min_us
                            .abs_diff(self.probe_round_min_us);
                        let tol = 1500u64.max(self.probe_round_min_us / 25);
                        if diff <= tol {
                            self.probe_flat_rounds += 1;
                        } else {
                            self.probe_flat_rounds = 0;
                        }
                    }
                    self.probe_prev_round_min_us = self.probe_round_min_us;
                    self.probe_round_min_us = 0;
                }
                self.probe_round_start_us = now_us;
            }

            if self.probe_rounds >= 2
                && (self.probe_last_sample_us == 0
                    || now_us >= self.probe_last_sample_us.saturating_add(2000))
            {
                let s = dq_us.min(1_000_000) >> 4;
                self.probe_stand_sum_us += dq_us;
                self.probe_stand_sq_sum += s * s;
                self.probe_stand_cnt += 1;
                self.probe_last_sample_us = now_us;
            }

            if now_us >= self.probe_deadline_us
                || (elapsed >= 150_000
                    && self.probe_rounds >= 3
                    && self.probe_stand_cnt >= 4
                    && (self.probe_flat_rounds >= 2
                        || standing_us
                            <= self.base_rtt_us
                                + self.jitter_us
                                + 1500u64.max(self.base_rtt_us / 20)))
            {
                self.finish_probe_rtt(now_us);
            } else {
                let tgt_q10 = ((self.probe_saved_cwnd_q10 * 70) / 100)
                    .max(u64::from(COPA_V5_MIN_CWND_PKTS) << 10);
                let frac = (((u128::from(elapsed) * 1024) / u128::from(srtt_eff)) as u64).min(1024);
                self.cwnd_q10 = ((self.probe_saved_cwnd_q10 * (1024 - frac)) + (tgt_q10 * frac))
                    >> 10;
                self.cwnd_q10 = self
                    .cwnd_q10
                    .max(u64::from(COPA_V5_MIN_CWND_PKTS) << 10);
                return (self.cwnd_q10 >> 10) as u32;
            }
        }

        // Track 4 s sliding max cwnd
        self.recent_cwnd_max.max(4_000_000, now_us, self.cwnd_q10);

        // ==================== PROBE_RTT TRIGGERS (loaded flows only) ====================
        if !app_limited
            && !low_flight
            && !self.slow_start
            && self.base_rtt_us > 0
            && self.loaded_since_us > 0
        {
            let pkt_us = self.pkt_us(mss);
            let shift_thresh = 5000u64
                .max((self.base_rtt_us * 15) / 100)
                .max(3 * pkt_us);
            let gap = 3_000_000u64 << self.anomaly_backoff.min(3);
            let floor_shifted = recent_min_us > self.base_rtt_us + shift_thresh;

            // Trigger A: R0 handover upward shift
            if floor_shifted {
                if self.shift_since_us == 0 {
                    self.shift_since_us = now_us;
                }
                if now_us >= self.shift_since_us.saturating_add((2 * srtt_eff).max(200_000))
                    && (self.last_probe_us == 0 || now_us >= self.last_probe_us.saturating_add(gap))
                {
                    self.shift_since_us = 0;
                    self.competitive = false;
                    self.start_probe_rtt(now_us, mss, true);
                    return (self.cwnd_q10 >> 10) as u32;
                }
            } else {
                self.shift_since_us = 0;
            }

            // Trigger B: Unmeasured jitter j (initial excess dq or cwnd shrinkage with ongoing MD)
            if !self.cfg.fixed_j() {
                let rmax = self.recent_cwnd_max.get();
                let init_jitter_check = self.last_probe_us == 0
                    && now_us >= self.loaded_since_us.saturating_add((3 * srtt_eff).max(200_000));
                let shrunk = init_jitter_check
                    || (rmax >= (8 << 10) && self.cwnd_q10 * 100 < rmax * 60)
                    || self.cwnd_q10 <= (6 << 10);
                let held_by_dq = dq_us > target_us
                    || (self.last_md_us > 0
                        && now_us <= self.last_md_us.saturating_add(2 * srtt_eff));
                if shrunk && held_by_dq {
                    if self.shrunk_round_start_us == 0 {
                        self.shrunk_round_start_us = now_us;
                    }
                    if now_us >= self.shrunk_round_start_us.saturating_add(srtt_eff) {
                        self.shrunk_round_start_us = now_us;
                        self.shrunk_rounds += 1;
                        if self.shrunk_rounds >= 2
                            && (self.last_probe_us == 0
                                || now_us >= self.last_probe_us.saturating_add(gap))
                        {
                            self.shrunk_rounds = 0;
                            self.competitive = false;
                            self.start_probe_rtt(now_us, mss, true);
                            return (self.cwnd_q10 >> 10) as u32;
                        }
                    }
                } else {
                    self.shrunk_rounds = 0;
                    self.shrunk_round_start_us = 0;
                }
            }

            // Trigger C: Periodic 10 s R0 refresh when min_rtt has expired and flow is steady
            if !self.competitive
                && now_us >= self.loaded_since_us.saturating_add(COPA_V5_PROBE_PERIOD_US)
                && (self.last_probe_us == 0
                    || now_us >= self.last_probe_us.saturating_add(COPA_V5_PROBE_PERIOD_US))
                && win_rtt_min_us > self.base_rtt_us + 1500u64.max(self.base_rtt_us / 40)
            {
                self.start_probe_rtt(now_us, mss, false);
                return (self.cwnd_q10 >> 10) as u32;
            }
        }

        // Optional delay-only competitive mode
        self.update_mode(now_us, recent_min_us);

        // ==================== Module 2: Feed 2-bin k estimator ====================
        if !self.slow_start
            && !self.competitive
            && self.base_rtt_us > 0
            && now_us >= self.k_suppress_until_us
        {
            let dt_nom = self.base_rtt_us.clamp(20_000, 100_000);
            if app_limited || self.velocity >= 4 {
                self.bin_dirty = true;
            }
            if self.bin_start_us == 0 {
                self.bin_start_us = now_us;
                self.bin_bytes = 0;
                self.bin_dirty = app_limited || self.velocity >= 4;
                self.bin_min_dq_us = dq_us;
            } else {
                if dq_us < self.bin_min_dq_us {
                    self.bin_min_dq_us = dq_us;
                }
                self.bin_bytes = self
                    .bin_bytes
                    .saturating_add(u64::from(acked_pkts) * u64::from(mss));
                if now_us >= self.bin_start_us.saturating_add(dt_nom) {
                    let dt = now_us - self.bin_start_us;
                    let max_dt = (4 * srtt_eff).max(500_000);
                    if !self.bin_dirty && self.bin_bytes > 0 && dt > 0 && dt <= max_dt {
                        let r_bps =
                            ((u128::from(self.bin_bytes) * 1_000_000) / u128::from(dt)) as u64;
                        let ref_bps = if self.has_pair {
                            self.prev_r_bps
                        } else {
                            self.prev_block_bps
                        };
                        let starved = self.bin_min_dq_us <= self.jitter_us + 1000
                            && ref_bps > 0
                            && r_bps * 100 < ref_bps * 90;
                        if !starved {
                            self.feed_k_bin(r_bps, dt, mss);
                        } else {
                            self.has_pair = false;
                        }
                    } else {
                        self.has_pair = false;
                    }
                    self.bin_start_us = now_us;
                    self.bin_bytes = 0;
                    self.bin_dirty = app_limited || self.velocity >= 4;
                    self.bin_min_dq_us = dq_us;
                }
            }
        }

        // Refresh target after any k update
        target_us = self.compute_target_dq(mss);
        self.dq_target_us = target_us;

        // ==================== Module 1: Single-loop Direct-Delay AIMD ====================
        if self.competitive {
            let bloat_ceil = (3 * self.base_rtt_us).max(90_000);
            if dq_us > bloat_ceil {
                let excess = dq_us - bloat_ceil;
                let dec_q10 = (((u128::from(acked_pkts) << 10) * u128::from(excess))
                    / (u128::from((self.base_rtt_us + dq_us).max(1000)) * 2))
                    as u64;
                self.cwnd_q10 = self
                    .cwnd_q10
                    .saturating_sub(dec_q10)
                    .max(u64::from(COPA_V5_MIN_CWND_PKTS) << 10);
            } else if !app_limited {
                let inc_q10 =
                    ((u128::from(acked_pkts) << 20) / u128::from(self.cwnd_q10.max(1024))) as u64;
                self.cwnd_q10 = self.cwnd_q10.saturating_add(inc_q10);
            }
            self.cwnd_q10 = self.cwnd_q10.clamp(
                u64::from(COPA_V5_MIN_CWND_PKTS) << 10,
                u64::from(COPA_V5_MAX_CWND_PKTS) << 10,
            );
            return (self.cwnd_q10 >> 10) as u32;
        }

        // App-limited guard: don't grow cwnd artificially, and don't shrink on benign noise
        if app_limited && (low_flight || dq_us <= target_us.max(self.jitter_us + 2000)) {
            return (self.cwnd_q10 >> 10) as u32;
        }

        if dq_us <= target_us {
            self.ss_over_since_us = 0;
            self.ss_over_acks = 0;
            self.dec_round_start_us = 0;

            if self.slow_start {
                self.cwnd_q10 = self.cwnd_q10.saturating_add(u64::from(acked_pkts) << 10);
            } else {
                // Velocity ramp after 2 consecutive AI RTTs (fast fade/BDP recovery; stays 1 at steady eq)
                if self.vel_round_start_us == 0 {
                    self.vel_round_start_us = now_us;
                } else if now_us >= self.vel_round_start_us.saturating_add(srtt_eff) {
                    self.vel_round_start_us = now_us;
                    self.up_rtts += 1;
                    if self.up_rtts >= 2 {
                        let cap = (self.cwnd_q10 >> 12).max(1); // <= cwnd / 4
                        if u64::from(self.velocity) < cap && self.velocity < (1 << 20) {
                            self.velocity <<= 1;
                        }
                    }
                }
                // AI: +v pkts/RTT distributed per ACK
                let inc_q10 = (((u128::from(acked_pkts) * u128::from(self.velocity)) << 20)
                    / u128::from(self.cwnd_q10.max(1024))) as u64;
                self.cwnd_q10 = self.cwnd_q10.saturating_add(inc_q10);
            }
        } else {
            if self.slow_start {
                let clear_q = (target_us * 2).max(self.jitter_us + 4000);
                if self.ss_over_since_us == 0 {
                    self.ss_over_since_us = now_us;
                }
                self.ss_over_acks += 1;
                if dq_us < clear_q {
                    if now_us < self.ss_over_since_us.saturating_add(srtt_us.max(20_000)) {
                        return (self.cwnd_q10 >> 10) as u32;
                    }
                } else if self.ss_over_acks < 2
                    || now_us < self.ss_over_since_us.saturating_add((srtt_us / 4).min(25_000))
                {
                    return (self.cwnd_q10 >> 10) as u32;
                }
                self.slow_start = false;
                self.ss_over_since_us = 0;
                self.ss_over_acks = 0;
                self.reset_velocity();
            }

            // Debounce sub-burst ACK-aggregation spikes (e.g. 1-2 ms reverse ACK flush trains).
            // Real queue congestion persists well beyond clamp(srtt/4, 2 ms, 10 ms).
            if self.ss_over_since_us == 0 {
                self.ss_over_since_us = now_us;
            }
            if now_us < self.ss_over_since_us.saturating_add((srtt_us >> 2).clamp(2000, 10_000)) {
                return (self.cwnd_q10 >> 10) as u32;
            }

            // Smooth per-ACK physical drain MD proportional to acked_pkts:
            //   dW = -0.75 * (dq - target) / (R0 + dq) * acked_pkts
            // Protected by two floors:
            //   1) non-queue BDP floor = deliv_bw * (R0 + j + w_opt);
            //   2) at most 0.5x total reduction per SRTT.
            self.reset_velocity();
            let excess = dq_us - target_us;
            let rtt_tot = (self.base_rtt_us + dq_us).max(1000);
            let dec_q10 = (((u128::from(acked_pkts) << 10) * u128::from(excess) * 3)
                / (u128::from(rtt_tot) * 4)) as u64;
            let mut deliv_bw = self.recent_deliv_bps;
            let mut floor_q10 = u64::from(COPA_V5_MIN_CWND_PKTS) << 10;

            if self.dec_round_start_us == 0
                || now_us >= self.dec_round_start_us.saturating_add(srtt_eff)
            {
                self.dec_round_start_us = now_us;
                self.dec_round_floor_q10 = (self.cwnd_q10 >> 1).max(floor_q10);
            }
            if self.dec_round_floor_q10 > floor_q10 {
                floor_q10 = self.dec_round_floor_q10;
            }

            if self.bw_ewma_bps > 0 && (deliv_bw == 0 || self.bw_ewma_bps < deliv_bw) {
                deliv_bw = self.bw_ewma_bps;
            }
            if deliv_bw > 0 && mss > 0 && !app_limited {
                let base_pipe_us = self.base_rtt_us + self.jitter_us + self.w_opt_us;
                let bdp_bytes = (u128::from(deliv_bw) * u128::from(base_pipe_us)) / 1_000_000;
                let goal_bw = ((bdp_bytes << 10) / u128::from(mss)) as u64;
                if goal_bw > floor_q10 {
                    floor_q10 = goal_bw;
                }
            }

            if self.cwnd_q10 > floor_q10 {
                let next_q10 = self.cwnd_q10.saturating_sub(dec_q10).max(floor_q10);
                self.cwnd_q10 = next_q10;
            }
            self.last_md_us = now_us;
        }

        self.cwnd_q10 = self.cwnd_q10.clamp(
            u64::from(COPA_V5_MIN_CWND_PKTS) << 10,
            u64::from(COPA_V5_MAX_CWND_PKTS) << 10,
        );
        (self.cwnd_q10 >> 10) as u32
    }
}
