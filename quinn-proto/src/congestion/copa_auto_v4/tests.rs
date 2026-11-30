//! Unit tests for `copa-auto-v4` (ported 1:1 from `test_v4.c` plus `Controller` integration tests).

use super::core::{
    COPA_V4_DELTA_INIT_Q20, COPA_V4_DELTA_MAX_Q20, COPA_V4_MIN_CWND_PKTS, CopaV4Cfg, CopaV4State,
};
use super::*;

fn cfg_for(mode_switching: bool, jitter_us: i32) -> CopaV4Cfg {
    CopaV4Cfg {
        mode_switching,
        jitter_us,
        theta_milli: 500,
        init_delta_q20: COPA_V4_DELTA_INIT_Q20,
    }
}

#[test]
fn loss_insensitivity() {
    let mut st = CopaV4State::new(cfg_for(true, 2000), 1_000_000, 20);
    st.slow_start = false;
    st.dq_target_us = 8000;
    st.delta_run_q20 = 104_858;
    st.delta_q20 = 104_858;
    st.k_us = 400;
    st.has_k = true;
    st.cwnd_q10 = 80 << 10;

    let before_cwnd = st.cwnd_q10;
    let before_delta = st.delta_q20;
    let before_drun = st.delta_run_q20;
    let before_tgt = st.dq_target_us;
    let before_k = st.k_us;

    for i in 0..50u64 {
        st.on_loss(1_000_000 + i * 50_000, false);
    }

    assert_eq!(st.cwnd_q10, before_cwnd);
    assert_eq!(st.delta_q20, before_delta);
    assert_eq!(st.delta_run_q20, before_drun);
    assert_eq!(st.dq_target_us, before_tgt);
    assert_eq!(st.k_us, before_k);
    assert!(!st.competitive);
}

#[test]
fn dispersion_dd1_and_ramp_zero() {
    let mut st = CopaV4State::new(cfg_for(false, 0), 0, 20);

    for _ in 0..20 {
        st.push_rate_bin(5_000_000, 40_000);
    }
    let k = st.compute_dispersion_k().unwrap();
    assert_eq!(k, 0);

    let mut st_ramp = CopaV4State::new(cfg_for(false, 0), 0, 20);
    for i in 0..20u64 {
        st_ramp.push_rate_bin(2_000_000 + i * 200_000, 40_000);
    }
    let k_ramp = st_ramp.compute_dispersion_k().unwrap();
    assert!(k_ramp <= 50, "k_ramp={k_ramp}");
}

#[test]
fn dispersion_ack_agg_cancellation() {
    let mut st = CopaV4State::new(cfg_for(false, 0), 0, 20);
    for i in 0..20 {
        let r = if (i % 2) == 0 { 6_500_000 } else { 3_500_000 };
        st.push_rate_bin(r, 40_000);
    }
    let k_est = st.compute_dispersion_k().unwrap();
    assert!(st.last_k1_us > 1000);
    assert_eq!(st.last_k4_us, 0);
    assert_eq!(k_est, 0);
}

#[test]
fn dispersion_fading_recovery() {
    // (a) Independent i.i.d. rate noise across 40 ms bins: k ~ 5000 us
    {
        let mut st = CopaV4State::new(cfg_for(false, 0), 0, 20);
        let mut seed: u32 = 424_242;
        let mut k_sum = 0u64;
        let mut trials = 0u64;
        for i in 0..60 {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            let u = (((seed >> 16) & 0x7fff) as f64 / 32768.0) * 2.0 - 1.0;
            let r = (5_000_000.0 * (1.0 + 0.866 * u)).max(500_000.0);
            st.push_rate_bin(r as u64, 40_000);
            if i >= 19
                && let Some(k) = st.compute_dispersion_k()
            {
                k_sum += k;
                trials += 1;
            }
        }
        let k_avg = k_sum / trials;
        assert!((2500..=10_000).contains(&k_avg), "k_avg={k_avg}");
    }

    // (b) Correlated two-state Markov fading (10 <-> 50 Mbps, mean 30, tau_c ~ 40 ms)
    {
        let mut st = CopaV4State::new(cfg_for(false, 0), 0, 20);
        let mut seed: u32 = 98_765;
        let mut state_hi = true;
        let mut k_sum = 0u64;
        let mut trials = 0u64;
        for i in 0..80 {
            let mut r_acc = 0.0;
            for _ in 0..2 {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                let u = ((seed >> 16) & 0x7fff) as f64 / 32768.0;
                if u < 0.25 {
                    state_hi = !state_hi;
                }
                r_acc += if state_hi { 6_250_000.0 } else { 1_250_000.0 };
            }
            st.push_rate_bin((r_acc / 2.0) as u64, 40_000);
            if i >= 19
                && let Some(k) = st.compute_dispersion_k()
            {
                k_sum += k;
                trials += 1;
            }
        }
        let k_avg = k_sum / trials;
        assert!((4000..=35_000).contains(&k_avg), "markov k_avg={k_avg}");
    }
}

#[test]
fn probe_empty_two_stage() {
    // (a) Empty queue at baseline: Stage 1 (0.90x) confirms empty and NEVER enters Stage 2
    {
        let mut st = CopaV4State::new(cfg_for(false, -1), 100_000, 40);
        st.slow_start = false;
        st.first_empty_done = true;
        st.has_jitter = true;
        st.jitter_us = 2000;
        st.base_rtt_us = 40_000;
        st.standing_us = 42_000;
        st.srtt_us = 42_000;
        st.bw_ewma_bps = 5_000_000;
        st.recent_deliv_bps = 5_000_000;

        st.start_probe_empty(200_000, 1448, true, false);
        assert_eq!(st.phase, CopaAutoV4Phase::ProbeEmpty);
        assert_eq!(st.empty_stage, 1);

        let mut t = 200_000;
        for _ in 0..40 {
            t += 10_000;
            st.on_ack(None, t, 42_000, 42_000, 2, 1448, 4_500_000, false, false);
            assert!(st.empty_stage <= 1);
            if st.phase == CopaAutoV4Phase::Cruise {
                break;
            }
        }
        assert_eq!(st.phase, CopaAutoV4Phase::Cruise);
        assert_eq!(st.base_rtt_us, 40_000);
    }

    // (b) Queued link: Stage 1 sees min_rtt drop at RTT 1 -> escalates to Stage 2 (0.75x)
    {
        let mut st = CopaV4State::new(cfg_for(false, -1), 100_000, 60);
        st.slow_start = false;
        st.first_empty_done = true;
        st.has_jitter = true;
        st.jitter_us = 0;
        st.base_rtt_us = 40_000;
        st.standing_us = 60_000;
        st.srtt_us = 40_000;
        st.bw_ewma_bps = 5_000_000;
        st.recent_deliv_bps = 5_000_000;

        st.start_probe_empty(200_000, 1448, true, false);
        assert_eq!(st.empty_stage, 1);

        let mut t = 200_000;
        let mut saw_stage2 = false;
        for _ in 0..50 {
            t += 10_000;
            let rtt = if t < 245_000 {
                60_000
            } else if t < 290_000 {
                54_000
            } else {
                40_000
            };
            st.on_ack(None, t, rtt, 45_000, 2, 1448, 4_000_000, false, false);
            if st.phase == CopaAutoV4Phase::ProbeEmpty && st.empty_stage == 2 {
                saw_stage2 = true;
            }
            if st.phase == CopaAutoV4Phase::Cruise {
                break;
            }
        }
        assert!(saw_stage2);
        assert_eq!(st.phase, CopaAutoV4Phase::Cruise);
        assert_eq!(st.base_rtt_us, 40_000);
    }

    // (c) Handover base RTT jump during Stage 1 -> Stage 2 lifts R0 and Stage 1 alone never lifts R0
    {
        let mut st = CopaV4State::new(cfg_for(false, -1), 100_000, 40);
        st.slow_start = false;
        st.first_empty_done = true;
        st.has_jitter = true;
        st.jitter_us = 0;
        st.base_rtt_us = 40_000;
        st.standing_us = 65_000;
        st.srtt_us = 40_000;
        st.bw_ewma_bps = 5_000_000;
        st.recent_deliv_bps = 5_000_000;

        st.start_probe_empty(200_000, 1448, true, false);
        assert_eq!(st.empty_stage, 1);

        let mut t = 200_000;
        for _ in 0..60 {
            t += 10_000;
            st.on_ack(None, t, 65_000, 65_000, 2, 1448, 4_000_000, false, false);
            if st.phase == CopaAutoV4Phase::Cruise {
                break;
            }
        }
        assert_eq!(st.phase, CopaAutoV4Phase::Cruise);
        assert!(st.base_rtt_us >= 60_000);
    }
}

#[test]
fn dd1_wired_stays_at_delta_half() {
    let mut st = CopaV4State::new(cfg_for(true, -1), 100_000, 10);
    let mss = 1448u32;
    let link_bps = 12_500_000.0;
    let mut t_us = 100_000u64;
    let mut q_bytes = 0.0f64;
    let mut deliv_acc = 0.0f64;

    for _ in 0..4000 {
        t_us += 2000;
        let pace = st.pacing_rate_bps(mss);
        let cwnd_pkts = st.cwnd_q10 >> 10;
        let cwnd_rate = (cwnd_pkts * u64::from(mss) * 1_000_000) / 40_000;
        let send_now = if pace > 0 && pace < cwnd_rate {
            pace as f64
        } else {
            cwnd_rate as f64
        };
        q_bytes = (q_bytes + (send_now - link_bps) * 0.002).clamp(0.0, 200_000.0);
        let deliv = if q_bytes > 0.0 {
            link_bps
        } else {
            send_now.min(link_bps)
        };
        deliv_acc += deliv * 0.002;
        let acked_pkts = (deliv_acc / f64::from(mss)) as u32;
        if acked_pkts == 0 {
            continue;
        }
        deliv_acc -= f64::from(acked_pkts) * f64::from(mss);
        let q_us = (q_bytes * 1e6 / link_bps) as u64;
        st.on_ack(None, t_us, 40_000 + q_us, 42_000, acked_pkts, mss, deliv as u64, false, false);
    }

    assert!(st.jitter_us <= 1000, "jitter={}", st.jitter_us);
    assert!(st.k_us <= 200, "k={}", st.k_us);
    assert!(st.delta_q20 >= 419_430, "delta_q20={}", st.delta_q20);
}

#[test]
fn starlink_jitter_unstarvation() {
    let mut st = CopaV4State::new(cfg_for(false, -1), 100_000, 10);
    let mss = 1448u32;
    let link_bps = 4_250_000.0;
    let mut t_us = 100_000u64;
    let mut q_bytes = 0.0f64;
    let mut deliv_acc = 0.0f64;

    for step in 0..8000 {
        t_us += 2000;
        let pace = st.pacing_rate_bps(mss);
        let cwnd_pkts = st.cwnd_q10 >> 10;
        let cwnd_rate = (cwnd_pkts * u64::from(mss) * 1_000_000) / 27_000;
        let send_now = (if pace > 0 && pace < cwnd_rate {
            pace as f64
        } else {
            cwnd_rate as f64
        })
        .min(10_000_000.0);
        q_bytes = (q_bytes + (send_now - link_bps) * 0.002).clamp(0.0, 200_000.0);
        let deliv = if q_bytes > 0.0 {
            link_bps
        } else {
            send_now.min(link_bps)
        };
        deliv_acc += deliv * 0.002;
        let acked_pkts = (deliv_acc / f64::from(mss)) as u32;
        if acked_pkts == 0 {
            continue;
        }
        deliv_acc -= f64::from(acked_pkts) * f64::from(mss);
        let q_us = (q_bytes * 1e6 / link_bps) as u64;
        let jit = if step % 12 == 0 { 0 } else { 7000 };
        st.on_ack(None, t_us, 20_000 + jit + q_us, 27_000, acked_pkts, mss, deliv as u64, false, false);
    }

    assert!(st.has_jitter);
    assert!((2500..=10_000).contains(&st.jitter_us), "j={}", st.jitter_us);
    assert!(st.dq_target_us > st.jitter_us + 1000);
    assert!(st.delta_q20 <= 85_000, "delta_q20={}", st.delta_q20);
}

#[test]
fn wireless_fading_and_jitter() {
    let mut st = CopaV4State::new(cfg_for(false, -1), 100_000, 10);
    let mut t_us = 100_000u64;
    let mss = 1448u32;
    let mut q_bytes = 0.0f64;
    let mut deliv_acc = 0.0f64;
    let mut pipe = [320_000.0f64; 23];

    for step in 0..8000usize {
        t_us += 2000;
        let phase = (t_us as f64) / 100_000.0;
        let cap_bps = (5_000_000.0 * (1.0 + 0.5 * (phase * 1.7).sin() + 0.25 * (phase * 3.1).cos()))
            .max(1_000_000.0);

        let pace = st.pacing_rate_bps(mss);
        let cwnd_pkts = st.cwnd_q10 >> 10;
        let cwnd_rate = (cwnd_pkts * u64::from(mss) * 1_000_000) / 46_000;
        let send_now = (if pace > 0 && pace < cwnd_rate {
            pace as f64
        } else {
            cwnd_rate as f64
        })
        .min(15_000_000.0);
        let arr = pipe[step % 23];
        pipe[step % 23] = send_now;

        q_bytes = (q_bytes + (arr - cap_bps) * 0.002).clamp(0.0, 500_000.0);
        let deliv = if q_bytes > 0.0 {
            cap_bps
        } else {
            arr.min(cap_bps)
        };
        deliv_acc += deliv * 0.002;
        let acked_pkts = (deliv_acc / f64::from(mss)) as u32;
        if acked_pkts == 0 {
            continue;
        }
        deliv_acc -= f64::from(acked_pkts) * f64::from(mss);
        let q_us = (q_bytes * 1e6 / 5_000_000.0) as u64;
        let jit = if step % 40 == 0 { 0 } else { 6000 };
        let rtt = 40_000 + jit + q_us;
        st.on_ack(None, t_us, rtt, rtt, acked_pkts, mss, deliv as u64, false, false);
    }

    assert!(st.has_jitter);
    assert!((3000..=10_000).contains(&st.jitter_us), "jitter={}", st.jitter_us);
    assert!(st.has_k && st.k_us > 50, "k={}", st.k_us);
    assert!(st.dq_target_us > st.jitter_us + 1000);
    assert!(st.delta_q20 < 200_000, "delta_q20={}", st.delta_q20);
}

#[test]
fn base_rtt_handover_jump() {
    let mut st = CopaV4State::new(cfg_for(true, -1), 100_000, 40);
    let mut t_us = 100_000u64;
    let mss = 1448u32;

    for _ in 0..500 {
        t_us += 4000;
        st.on_ack(None, t_us, 30_000, 30_000, 2, mss, 5_000_000, false, false);
    }
    assert_eq!(st.base_rtt_us, 30_000);

    for _ in 0..3000 {
        t_us += 4000;
        st.on_ack(None, t_us, 80_000, 80_000, 2, mss, 5_000_000, false, false);
    }
    assert!((75_000..=85_000).contains(&st.base_rtt_us), "base={}", st.base_rtt_us);
}

#[test]
fn probe_empty_delack_subtraction() {
    let mut st = CopaV4State::new(cfg_for(true, -1), 100_000, 20);
    st.slow_start = false;
    st.base_rtt_us = 100_000;
    st.standing_us = 100_000;
    st.srtt_us = 100_000;
    st.bw_ewma_bps = 200_000;
    st.recent_deliv_bps = 200_000;
    st.last_mss = 1448;

    st.start_probe_empty(200_000, 1448, false, false);
    assert_eq!(st.phase, CopaAutoV4Phase::ProbeEmpty);

    let mut t_us = 200_000;
    for _ in 0..40 {
        t_us += 20_000;
        st.on_ack(None, t_us, 110_000, 105_000, 2, 1448, 140_000, false, false);
        if st.phase == CopaAutoV4Phase::Cruise {
            break;
        }
    }
    assert_eq!(st.phase, CopaAutoV4Phase::Cruise);
    assert!(st.has_jitter);
    assert!(st.jitter_us <= 500, "jitter={}", st.jitter_us);
}

#[test]
fn slow_start_single_spike_debounce() {
    let mut st = CopaV4State::new(cfg_for(true, -1), 100_000, 10);
    st.on_ack(None, 100_000, 102_000, 102_000, 1, 1448, 1_000_000, false, false);
    assert!(st.slow_start);

    st.on_ack(None, 160_000, 204_000, 102_000, 1, 1448, 1_000_000, false, false);
    assert!(st.slow_start);

    st.on_ack(None, 165_000, 102_000, 102_000, 1, 1448, 1_000_000, false, false);
    assert!(st.slow_start);

    st.on_ack(None, 230_000, 204_000, 102_000, 1, 1448, 1_000_000, false, false);
    assert!(st.slow_start);
    st.on_ack(None, 256_000, 204_000, 102_000, 1, 1448, 1_000_000, false, false);
    assert!(!st.slow_start);
}

#[test]
fn j_jump_recovery() {
    let mut st = CopaV4State::new(cfg_for(true, -1), 100_000, 80);
    st.slow_start = false;
    st.first_empty_done = true;
    st.has_jitter = true;
    st.jitter_us = 2000;
    st.base_rtt_us = 20_000;
    st.peak_bdp_q10 = 100 << 10;
    st.bw_ewma_bps = 6_000_000;
    st.recent_deliv_bps = 4_000_000;
    st.recent_cwnd_max.reset(100_000, 80 << 10);
    st.cwnd_q10 = 14 << 10;

    let mut t_us = 200_000;
    let mut triggered_empty = false;
    for i in 0..600 {
        t_us += 4000;
        let rtt = if i % 12 == 0 { 20_000 } else { 32_000 };
        st.on_ack(None, t_us, rtt, 30_000, 2, 1448, 4_000_000, false, false);
        if st.phase == CopaAutoV4Phase::ProbeEmpty {
            triggered_empty = true;
        }
    }
    assert!(triggered_empty);
    assert!(st.jitter_us >= 5000, "j={}", st.jitter_us);
    assert!(st.delta_q20 <= 157_286, "delta_q20={}", st.delta_q20);
}

#[test]
fn probe_empty_high_jitter_zero_old_j() {
    let mut st = CopaV4State::new(cfg_for(true, -1), 100_000, 10);
    st.slow_start = false;
    st.base_rtt_us = 20_000;
    st.bw_ewma_bps = 3_000_000;
    st.recent_deliv_bps = 3_000_000;

    st.start_probe_empty(200_000, 1448, false, false);
    assert_eq!(st.phase, CopaAutoV4Phase::ProbeEmpty);
    assert_eq!(st.empty_stage, 2);
    assert_eq!(st.jitter_us, 0);

    let mut t_us = 200_000;
    for i in 0..120 {
        if st.phase != CopaAutoV4Phase::ProbeEmpty {
            break;
        }
        t_us += 6000;
        let rtt = if i == 3 || i == 15 {
            20_500
        } else if i % 2 == 0 {
            26_000
        } else {
            38_000
        };
        st.on_ack(None, t_us, rtt, 30_000, 2, 1448, 2_250_000, false, false);
    }
    assert_eq!(st.phase, CopaAutoV4Phase::Cruise);
    assert!(st.has_jitter);
    assert!(st.first_empty_done);
    assert!(st.jitter_us >= 3000, "j={}", st.jitter_us);
    assert_eq!(st.base_rtt_us, 20_000);
}

#[test]
fn probe_empty_cap_drop_no_false_r0_lift() {
    let mut st = CopaV4State::new(cfg_for(true, -1), 490_000, 40);
    st.slow_start = false;
    st.first_empty_done = true;
    st.has_jitter = true;
    st.jitter_us = 2000;
    st.base_rtt_us = 20_000;
    st.srtt_us = 22_000;
    st.bw_ewma_bps = 5_000_000;
    st.recent_deliv_bps = 5_000_000;

    st.start_probe_empty(500_000, 1448, false, true);
    let initial_pacing = st.phase_pacing_bps;

    let mut t_us = 500_000;
    for i in 0..180u64 {
        if st.phase != CopaAutoV4Phase::ProbeEmpty {
            break;
        }
        t_us += 6000;
        let rtt = 42_000 + i * 400;
        st.on_ack(None, t_us, rtt, 50_000, 2, 1448, 1_500_000, false, false);
    }
    assert_eq!(st.phase, CopaAutoV4Phase::Cruise);
    assert!(st.empty_ref_bw_bps < initial_pacing);
    assert_eq!(st.base_rtt_us, 20_000);
}

#[test]
fn rate_bin_ignores_empty_queue_cwnd_dip() {
    let mut st = CopaV4State::new(cfg_for(true, -1), 100_000, 125);
    st.slow_start = false;
    st.first_empty_done = true;
    st.has_jitter = true;
    st.jitter_us = 0;
    st.base_rtt_us = 42_000;
    st.bw_ewma_bps = 4_375_000;
    st.recent_deliv_bps = 4_375_000;

    let mut t_us = 100_000;
    for i in 0..400 {
        t_us += 5000;
        let dip = ((i / 10) % 4) == 2;
        let acked = if dip { 10 } else { 15 };
        let deliv = if dip { 2_800_000 } else { 4_375_000 };
        st.on_ack(None, t_us, 42_000, 42_000, acked, 1448, deliv, false, false);
    }
    assert_eq!(st.k_us, 0);
    assert_eq!(st.delta_q20, COPA_V4_DELTA_MAX_Q20);
}

#[test]
fn handover_r0_lift_under_cwnd_starvation() {
    let mut st = CopaV4State::new(cfg_for(true, -1), 100_000, 5);
    st.slow_start = false;
    st.first_empty_done = true;
    st.has_jitter = true;
    st.jitter_us = 0;
    st.base_rtt_us = 42_000;
    st.peak_bdp_q10 = 100 << 10;
    st.bw_ewma_bps = 110_000;
    st.recent_deliv_bps = 110_000;

    let mut t_us = 100_000;
    for _ in 0..400 {
        t_us += 10_000;
        st.on_ack(None, t_us, 55_000, 55_000, 2, 1448, 1_500_000, false, false);
    }
    assert!((53_000..=56_000).contains(&st.base_rtt_us), "base={}", st.base_rtt_us);
}

#[test]
fn controller_wrapper_loss_insensitivity_and_pacing() {
    let t0 = Instant::now();
    let mut cfg = CopaAutoV4Config::copa_auto_v4_nc();
    cfg.probe_epoch(Some(t0)).jitter_floor_ms(2.0).tradeoff(0.5);
    let mut c = CopaAutoV4::new(Arc::new(cfg), t0, 1200);
    let mut rtt = RttEstimator::new(Duration::from_millis(40));
    rtt.update(Duration::ZERO, Duration::from_millis(40));

    let send_t = t0 + Duration::from_millis(10);
    let ack_t = t0 + Duration::from_millis(50);
    c.on_packet_sent(send_t, 1200, 0, SpaceId::Data);
    c.on_ack(ack_t, send_t, 1200, 0, SpaceId::Data, false, &rtt);
    c.on_end_acks(ack_t, 0, false, Some(0), SpaceId::Data);

    let w_before = c.window();
    let d_before = c.delta();
    assert!(c.metrics().pacing_rate.is_some());
    assert_eq!(c.min_rtt(), Some(Duration::from_millis(40)));
    assert_eq!(c.queueing_delay(), Duration::ZERO);
    assert_eq!(c.velocity(), 1);

    // Non-persistent congestion in default mode must be a complete no-op
    c.on_congestion_event(
        t0 + Duration::from_millis(60),
        t0 + Duration::from_millis(15),
        false,
        false,
        1200,
        1,
        SpaceId::Data,
    );
    assert_eq!(c.window(), w_before);
    assert_eq!(c.delta(), d_before);

    // Persistent congestion resets to MIN_CWND_PKTS * mtu and re-enters slow start
    c.on_congestion_event(
        t0 + Duration::from_millis(200),
        t0 + Duration::from_millis(50),
        true,
        false,
        1200,
        2,
        SpaceId::Data,
    );
    assert_eq!(c.window(), u64::from(COPA_V4_MIN_CWND_PKTS) * 1200);
    assert!(c.in_slow_start());
}

#[test]
fn controller_factory_presets_clone_box_and_mtu_update() {
    let t0 = Instant::now();
    for (mut cfg, exp_ms) in [
        (CopaAutoV4Config::default(), true),
        (CopaAutoV4Config::copa_auto_v4_nc(), false),
    ] {
        cfg.init_delta(0.5);
        assert_eq!(cfg.mode_switching, exp_ms);
        let ctrl = Arc::new(cfg).build(t0, 1200);
        let cloned = ctrl.clone_box();
        let down = cloned.into_any().downcast::<CopaAutoV4>().expect("CopaAutoV4");
        assert!((down.delta() - 0.5).abs() < 1e-5);
        assert_eq!(down.estimate().phase, CopaAutoV4Phase::Cruise);
    }

    let mut c = CopaAutoV4::new(Arc::new(CopaAutoV4Config::default()), t0, 1200);
    c.on_congestion_event(t0, t0, true, false, 1200, 0, SpaceId::Data);
    assert_eq!(c.window(), u64::from(COPA_V4_MIN_CWND_PKTS) * 1200);
    c.on_mtu_update(1500);
    assert_eq!(c.window(), u64::from(COPA_V4_MIN_CWND_PKTS) * 1500);
    assert_eq!(c.initial_window(), CopaAutoV4Config::default().initial_window);
    assert!(!c.is_competitive());
}
