//! Unit tests for `copa-auto-v5`, ported 1:1 from `test_v5.c` plus QUIC `Controller` integration tests.

use std::sync::Arc;

use super::core::{COPA_V5_MIN_CWND_PKTS, CopaV5Cfg, CopaV5State};
use super::math::copa_target_dq_us;
use super::{CopaAutoV5, CopaAutoV5Config, CopaAutoV5Phase};
use crate::congestion::{Controller, ControllerFactory};
use crate::connection::RttEstimator;
use crate::packet::SpaceId;
use crate::{Duration, Instant};

fn cfg_for(mode_switching: bool, jitter_us: i32) -> CopaV5Cfg {
    CopaV5Cfg {
        mode_switching,
        jitter_us,
        theta_milli: 500,
    }
}

#[test]
fn target_dq_closed_form() {
    // theta = 0.5 -> j + sqrt(k * R0')
    assert_eq!(copa_target_dq_us(2000, 5000, 40_000, 500), 2000 + 14_142);
    // theta > 0.5 favors throughput (larger target); theta < 0.5 favors delay (smaller target)
    let lo = copa_target_dq_us(0, 5000, 40_000, 250);
    let mid = copa_target_dq_us(0, 5000, 40_000, 500);
    let hi = copa_target_dq_us(0, 5000, 40_000, 750);
    assert!(lo < mid && mid < hi, "lo={lo} mid={mid} hi={hi}");
}

#[test]
fn loss_insensitivity_and_nc_flag() {
    let mut st = CopaV5State::new(cfg_for(false, 2000), 1_000_000, 80);
    st.slow_start = false;
    st.base_rtt_us = 40_000;
    st.srtt_us = 42_000;
    st.dq_target_us = 5000;

    let before_cwnd = st.cwnd_q10;
    for i in 0..50u64 {
        st.on_loss(1_000_000 + i * 50_000, false);
    }
    assert_eq!(st.cwnd_q10, before_cwnd);
    assert!(!st.competitive);

    // Even with sustained high queue, -nc MUST NEVER enter competitive mode
    let mut t = 1_000_000u64;
    for _ in 0..200 {
        t += 10_000;
        st.on_ack(t, 120_000, 120_000, 2, 1448, 5_000_000, false, false);
    }
    assert!(!st.competitive);

    // With mode_switching=true (copa-auto-v5), sustained CUBIC-like queue enters competitive
    let mut st = CopaV5State::new(cfg_for(true, 0), 1_000_000, 80);
    st.slow_start = false;
    st.base_rtt_us = 40_000;
    st.srtt_us = 80_000;
    st.last_probe_us = 1_000_000; // handover already checked
    t = 1_000_000;
    for i in 0..150u64 {
        t += 10_000;
        let rtt = 90_000 + (i % 6) * 5000;
        st.on_ack(t, rtt, 80_000, 2, 1448, 5_000_000, false, false);
    }
    assert!(st.competitive);
    let comp_before = st.cwnd_q10;
    st.on_loss(t + 10_000, false);
    assert!(st.cwnd_q10 < comp_before);
}

#[test]
fn k_estimator_cases() {
    // (a) Constant D/D/1 -> k == 0
    {
        let mut st = CopaV5State::new(cfg_for(false, 0), 0, 40);
        st.base_rtt_us = 40_000;
        st.bw_ewma_bps = 6_250_000;
        for _ in 0..30 {
            st.feed_k_bin(6_250_000, 40_000, 1448);
        }
        assert_eq!(st.k_us, 0);
        assert_eq!(st.w_opt_us, 0);
    }

    // (b) Alternating ACK-agg / TDD noise (6 MB/s, 3 MB/s) -> 2-bin average kills it to 0
    {
        let mut st = CopaV5State::new(cfg_for(false, 0), 0, 40);
        st.base_rtt_us = 40_000;
        st.bw_ewma_bps = 4_500_000;
        for i in 0..30 {
            let r = if i % 2 == 0 { 6_000_000 } else { 3_000_000 };
            st.feed_k_bin(r, 40_000, 1448);
        }
        assert_eq!(st.k_us, 0);
        assert_eq!(st.w_opt_us, 0);
    }

    // (c) Smooth linear ramp (40 -> 80 Mbps over 16 bins) -> d_bar kills ramp without OLS
    {
        let mut st = CopaV5State::new(cfg_for(false, 0), 0, 40);
        st.base_rtt_us = 40_000;
        st.bw_ewma_bps = 7_500_000;
        for i in 0..40u64 {
            st.feed_k_bin(5_000_000 + i * 250_000, 40_000, 1448);
        }
        assert!(st.k_us <= 100, "k_us={}", st.k_us);
    }

    // (d) Wi-Fi single step drop (60 -> 24 Mbps on 8 ms RTT): resists explosion & decays
    {
        let mut st = CopaV5State::new(cfg_for(false, 0), 0, 40);
        st.base_rtt_us = 8000;
        st.bw_ewma_bps = 7_500_000;
        for _ in 0..12 {
            st.feed_k_bin(7_500_000, 20_000, 1448);
        }
        assert_eq!(st.k_us, 0);
        let mut peak_w = 0u64;
        for _ in 0..30 {
            st.feed_k_bin(3_000_000, 20_000, 1448);
            peak_w = peak_w.max(st.w_opt_us);
        }
        assert!(peak_w <= 1500, "peak_w={peak_w}");
        assert_eq!(st.w_opt_us, 0);
    }

    // (e) Uniform fading noise: CV^2 = 0.25, dt = 40 ms -> true k = 5000 us
    let mut seed = 424_242u32;
    {
        let mut st = CopaV5State::new(cfg_for(false, 0), 0, 40);
        st.base_rtt_us = 40_000;
        st.bw_ewma_bps = 5_000_000;
        let mut k_sum = 0u64;
        let mut trials = 0u64;
        for i in 0..200 {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            let u = (f64::from((seed >> 16) & 0x7fff) / 32_768.0) * 2.0 - 1.0;
            let r = (5_000_000.0 * (1.0 + 0.866 * u)).max(500_000.0);
            st.feed_k_bin(r as u64, 40_000, 1448);
            if i >= 60 && i % 2 == 1 {
                k_sum += st.k_us;
                trials += 1;
            }
        }
        let k_avg = k_sum / trials;
        assert!((3000..=7500).contains(&k_avg), "unif k_avg={k_avg}");
    }

    // (f) Non-Gaussian bimodal square-wave fading (CV^2 = 0.25, dt = 40 ms -> true k = 5000 us)
    {
        let mut st = CopaV5State::new(cfg_for(false, 0), 0, 40);
        st.base_rtt_us = 40_000;
        st.bw_ewma_bps = 5_000_000;
        let mut k_sq_sum = 0u64;
        let mut sq_trials = 0u64;
        for i in 0..200 {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            let sign = if ((seed >> 16) & 1) != 0 { 1.0 } else { -1.0 };
            let r = 5_000_000.0 * (1.0 + 0.5 * sign);
            st.feed_k_bin(r as u64, 40_000, 1448);
            if i >= 60 && i % 2 == 1 {
                k_sq_sum += st.k_us;
                sq_trials += 1;
            }
        }
        let k_sq_avg = k_sq_sum / sq_trials;
        assert!((3000..=7500).contains(&k_sq_avg), "bimodal k_sq_avg={k_sq_avg}");
    }

    // (g) Heavy-tailed Laplace fading (CV^2 = 0.25, dt = 40 ms -> true k = 5000 us)
    {
        let mut st = CopaV5State::new(cfg_for(false, 0), 0, 40);
        st.base_rtt_us = 40_000;
        st.bw_ewma_bps = 5_000_000;
        let mut k_lap_sum = 0u64;
        let mut lap_trials = 0u64;
        for i in 0..240 {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            let u1 = (f64::from((seed >> 16) & 0x7fff) + 0.5) / 32_768.0;
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            let sgn = if ((seed >> 16) & 1) != 0 { 1.0 } else { -1.0 };
            let z = (-0.353_553 * u1.ln() * sgn).clamp(-0.9, 2.5);
            let r = 5_000_000.0 * (1.0 + z);
            st.feed_k_bin(r as u64, 40_000, 1448);
            if i >= 60 && i % 2 == 1 {
                k_lap_sum += st.k_us;
                lap_trials += 1;
            }
        }
        let k_lap_avg = k_lap_sum / lap_trials;
        assert!(
            (2500..=8000).contains(&k_lap_avg),
            "laplace k_lap_avg={k_lap_avg}"
        );
    }

    // (h) Single step drop followed immediately by tiny +/-3% noise -> stays deadzoned near 0
    {
        let mut st = CopaV5State::new(cfg_for(false, 0), 0, 40);
        st.base_rtt_us = 20_000;
        st.bw_ewma_bps = 7_500_000;
        for _ in 0..10 {
            st.feed_k_bin(7_500_000, 20_000, 1448);
        }
        let mut peak_step_noise_k = 0u64;
        for i in 0..24 {
            let jitter = if i % 4 < 2 { 90_000 } else { 0 };
            st.feed_k_bin(3_000_000 + jitter, 20_000, 1448);
            peak_step_noise_k = peak_step_noise_k.max(st.k_us);
        }
        assert!(
            peak_step_noise_k <= 200,
            "peak_step_noise_k={peak_step_noise_k}"
        );
    }
}

#[test]
fn dd1_wired_low_delay() {
    let mut st = CopaV5State::new(cfg_for(true, -1), 100_000, 10);
    let mut t_us = 100_000u64;
    let link_bps = 6_250_000u64; // 50 Mbps
    let mss = 1448u32;
    let mut q_bytes = 0.0f64;
    let mut pipe = [360_000.0f64; 20];

    let mut q_sum = 0u64;
    let mut q_cnt = 0u64;
    let mut deliv_sum = 0.0f64;

    for step in 0..5000usize {
        t_us += 2000;
        let pace = st.pacing_rate_bps(mss);
        let cwnd_pkts = st.cwnd_q10 >> 10;
        let cur_q_us = (q_bytes * 1e6 / link_bps as f64) as u64;
        let cwnd_rate = (cwnd_pkts * u64::from(mss) * 1_000_000) / (40_000 + cur_q_us);
        let send_now = if pace > 0 && pace < cwnd_rate {
            pace as f64
        } else {
            cwnd_rate as f64
        };
        let arr = pipe[step % 20];
        pipe[step % 20] = send_now;
        q_bytes = (q_bytes + (arr - link_bps as f64) * 0.002).max(0.0);
        let deliv = if q_bytes > 0.0 {
            link_bps as f64
        } else {
            arr.min(link_bps as f64)
        };
        let q_us = (q_bytes * 1e6 / link_bps as f64) as u64;
        let acked = ((deliv * 0.002 / f64::from(mss) + 0.5) as u32).max(1);
        st.on_ack(
            t_us,
            40_000 + q_us,
            40_000 + q_us,
            acked,
            mss,
            deliv as u64,
            false,
            false,
        );
        if step >= 1000 {
            q_sum += q_us;
            q_cnt += 1;
            deliv_sum += deliv;
        }
    }

    let util = (deliv_sum / q_cnt as f64) / link_bps as f64;
    let avg_q_ms = (q_sum as f64 / q_cnt as f64) / 1000.0;
    assert!(util >= 0.94, "util={util}");
    assert!(avg_q_ms <= 3.0, "avg_q_ms={avg_q_ms}");
    assert_eq!(st.k_us, 0);
}

#[test]
fn starlink_jitter_unstarvation() {
    let mut st = CopaV5State::new(cfg_for(false, -1), 100_000, 10);
    let mut t_us = 100_000u64;
    let link_bps = 4_250_000u64; // 34 Mbps
    let mss = 1448u32;
    let mut q_bytes = 0.0f64;
    let mut pipe = [500_000.0f64; 10];

    let mut deliv_sum = 0.0f64;
    let mut deliv_cnt = 0u64;
    for step in 0..5000usize {
        t_us += 2000;
        let pace = st.pacing_rate_bps(mss);
        let cwnd_pkts = st.cwnd_q10 >> 10;
        let cwnd_rate = (cwnd_pkts * u64::from(mss) * 1_000_000) / 27_000;
        let send_now = (if pace > 0 && pace < cwnd_rate {
            pace as f64
        } else {
            cwnd_rate as f64
        })
        .min(15_000_000.0);
        let arr = pipe[step % 10];
        pipe[step % 10] = send_now;

        q_bytes = (q_bytes + (arr - link_bps as f64) * 0.002).clamp(0.0, 500_000.0);
        let deliv = if q_bytes > 0.0 {
            link_bps as f64
        } else {
            arr.min(link_bps as f64)
        };
        let q_us = (q_bytes * 1e6 / link_bps as f64) as u64;
        let jit = if step % 12 == 0 { 0 } else { 7000 };
        st.on_ack(
            t_us,
            20_000 + jit + q_us,
            27_000,
            2,
            mss,
            deliv as u64,
            false,
            false,
        );
        if step >= 1500 {
            deliv_sum += deliv;
            deliv_cnt += 1;
        }
    }

    let util = (deliv_sum / deliv_cnt as f64) / link_bps as f64;
    assert!(st.has_jitter);
    assert!(
        (2000..=10_000).contains(&st.jitter_us),
        "j={}",
        st.jitter_us
    );
    assert!(util >= 0.85, "util={util}");
}

#[test]
fn bandwidth_10x_step_drop_and_rebound() {
    let mut st = CopaV5State::new(cfg_for(false, 0), 100_000, 10);
    let mut t_us = 100_000u64;
    let mss = 1448u32;
    let mut q_bytes = 0.0f64;
    let mut pipe = [1_000_000.0f64; 10];

    let mut run_phase = |steps: usize, link_bps: u64| -> u64 {
        for step in 0..steps {
            t_us += 2000;
            let cwnd_pkts = st.cwnd_q10 >> 10;
            let cur_q = (q_bytes * 1e6 / link_bps as f64) as u64;
            let cwnd_rate = (cwnd_pkts * u64::from(mss) * 1_000_000) / (20_000 + cur_q);
            let arr = pipe[step % 10];
            pipe[step % 10] = cwnd_rate as f64;
            q_bytes = (q_bytes + (arr - link_bps as f64) * 0.002).max(0.0);
            let deliv = if q_bytes > 0.0 {
                link_bps as f64
            } else {
                arr.min(link_bps as f64)
            };
            let q_us = (q_bytes * 1e6 / link_bps as f64) as u64;
            let acked = ((deliv * 0.002 / f64::from(mss)) as u32).max(1);
            st.on_ack(
                t_us,
                20_000 + q_us,
                20_000 + q_us,
                acked,
                mss,
                deliv as u64,
                false,
                false,
            );
        }
        st.cwnd_q10 >> 10
    };

    // Phase 1: 480 Mbps (60 MB/s), R0 = 20 ms -> BDP ~ 830 pkts
    let cwnd_hi = run_phase(1000, 60_000_000);
    assert!(cwnd_hi >= 700, "cwnd_hi={cwnd_hi}");

    // Phase 2: Sudden 10x drop to 48 Mbps (6 MB/s) -> must drain quickly
    let cwnd_lo = run_phase(250, 6_000_000);
    assert!((55..=140).contains(&cwnd_lo), "cwnd_lo={cwnd_lo}");

    // Phase 3: Rebound back to 480 Mbps -> velocity ramp must recover
    let cwnd_rebound = run_phase(350, 60_000_000);
    assert!(cwnd_rebound >= 650, "cwnd_rebound={cwnd_rebound}");
}

#[test]
fn two_flow_fairness() {
    let cfg = cfg_for(false, 0);
    let mut f1 = CopaV5State::new(cfg, 100_000, 120);
    let mut f2 = CopaV5State::new(cfg, 100_000, 10);
    f1.slow_start = false;
    f2.slow_start = false;
    f1.base_rtt_us = 40_000;
    f2.base_rtt_us = 40_000;

    let mut t_us = 100_000u64;
    let link_bps = 6_250_000u64; // 50 Mbps -> total BDP ~ 172 pkts
    let mss = 1448u32;
    let mut q_bytes = 0.0f64;
    let mut acc1 = 0.0f64;
    let mut acc2 = 0.0f64;

    for _ in 0..6000 {
        t_us += 2000;
        let rtt = 40_000 + (q_bytes * 1e6 / link_bps as f64) as u64;
        let w1 = (f1.cwnd_q10 >> 10) as f64;
        let w2 = (f2.cwnd_q10 >> 10) as f64;
        let r1 = w1 * f64::from(mss) * 1e6 / rtt as f64;
        let r2 = w2 * f64::from(mss) * 1e6 / rtt as f64;
        let tot = r1 + r2;
        q_bytes = (q_bytes + (tot - link_bps as f64) * 0.002).max(0.0);
        let deliv = if q_bytes > 0.0 {
            link_bps as f64
        } else {
            tot.min(link_bps as f64)
        };
        let d1 = deliv * (r1 / (tot + 1.0));
        let d2 = deliv * (r2 / (tot + 1.0));
        acc1 += d1 * 0.002;
        acc2 += d2 * 0.002;
        let a1 = (acc1 / f64::from(mss)) as u32;
        let a2 = (acc2 / f64::from(mss)) as u32;
        acc1 -= f64::from(a1) * f64::from(mss);
        acc2 -= f64::from(a2) * f64::from(mss);
        if a1 > 0 {
            f1.on_ack(t_us, rtt, rtt, a1, mss, d1 as u64, false, false);
        }
        if a2 > 0 {
            f2.on_ack(t_us, rtt, rtt, a2, mss, d2 as u64, false, false);
        }
    }

    let w1 = (f1.cwnd_q10 >> 10) as f64;
    let w2 = (f2.cwnd_q10 >> 10) as f64;
    let jain = (w1 + w2) * (w1 + w2) / (2.0 * (w1 * w1 + w2 * w2));
    assert!(jain >= 0.98, "w1={w1} w2={w2} jain={jain}");
}

#[test]
fn handover_jump_cap_drop_safety_and_delack() {
    // (a) Handover R0 jump 30 -> 80 ms
    {
        let mut st = CopaV5State::new(cfg_for(true, -1), 100_000, 20);
        let mut t_us = 100_000u64;
        for _ in 0..400 {
            t_us += 4000;
            st.on_ack(t_us, 30_000, 30_000, 2, 1448, 5_000_000, false, false);
        }
        assert_eq!(st.base_rtt_us, 30_000);
        for _ in 0..1500 {
            t_us += 4000;
            st.on_ack(t_us, 80_000, 80_000, 2, 1448, 5_000_000, false, false);
        }
        assert!(
            (75_000..=85_000).contains(&st.base_rtt_us),
            "base={}",
            st.base_rtt_us
        );
    }

    // (b) Simultaneous cap drop with growing queue MUST NOT lift R0
    {
        let mut st = CopaV5State::new(cfg_for(true, -1), 490_000, 40);
        st.slow_start = false;
        st.base_rtt_us = 20_000;
        st.srtt_us = 22_000;
        st.bw_ewma_bps = 5_000_000;
        st.recent_deliv_bps = 5_000_000;
        st.start_probe_rtt(500_000, 1448, true);
        assert_eq!(st.phase(), CopaAutoV5Phase::ProbeRtt);
        let mut t_us = 500_000u64;
        for i in 0..180u64 {
            if !st.in_probe {
                break;
            }
            t_us += 6000;
            let rtt = 42_000 + i * 400;
            st.on_ack(t_us, rtt, 50_000, 2, 1448, 1_500_000, false, false);
        }
        assert_eq!(st.phase(), CopaAutoV5Phase::Cruise);
        assert_eq!(st.base_rtt_us, 20_000);
    }

    // (c) Delayed-ACK bias subtraction during slow-link PROBE_RTT
    {
        let mut st = CopaV5State::new(cfg_for(true, -1), 100_000, 20);
        st.slow_start = false;
        st.base_rtt_us = 100_000;
        st.standing_us = 100_000;
        st.srtt_us = 100_000;
        st.bw_ewma_bps = 200_000;
        st.recent_deliv_bps = 200_000;
        st.start_probe_rtt(200_000, 1448, false);
        let mut t_us = 200_000u64;
        for _ in 0..60 {
            if !st.in_probe {
                break;
            }
            t_us += 20_000;
            st.on_ack(t_us, 110_000, 105_000, 2, 1448, 140_000, false, false);
        }
        assert!(!st.in_probe);
        assert!(st.has_jitter);
        assert!(st.jitter_us <= 500, "j={}", st.jitter_us);
    }
}

#[test]
fn slow_start_single_spike_debounce() {
    let mut st = CopaV5State::new(cfg_for(true, -1), 100_000, 10);
    st.on_ack(100_000, 102_000, 102_000, 1, 1448, 1_000_000, false, false);
    assert!(st.slow_start);

    st.on_ack(160_000, 204_000, 102_000, 1, 1448, 1_000_000, false, false);
    assert!(st.slow_start);
    st.on_ack(165_000, 102_000, 102_000, 1, 1448, 1_000_000, false, false);
    assert!(st.slow_start);

    st.on_ack(230_000, 204_000, 102_000, 1, 1448, 1_000_000, false, false);
    assert!(st.slow_start);
    st.on_ack(256_000, 204_000, 102_000, 1, 1448, 1_000_000, false, false);
    assert!(!st.slow_start);
}

#[test]
fn controller_wrapper_loss_insensitivity_and_pacing() {
    let t0 = Instant::now();
    let mut cfg = CopaAutoV5Config::copa_auto_v5_nc();
    cfg.jitter_floor_ms(2.0).tradeoff(0.5);
    let mut c = CopaAutoV5::new(Arc::new(cfg), t0, 1200);
    let mut rtt = RttEstimator::new(Duration::from_millis(40));
    rtt.update(Duration::ZERO, Duration::from_millis(40));

    let send_t = t0 + Duration::from_millis(10);
    let ack_t = t0 + Duration::from_millis(50);
    c.on_packet_sent(send_t, 1200, 0, SpaceId::Data);
    c.on_ack(ack_t, send_t, 1200, 0, SpaceId::Data, false, &rtt);
    c.on_end_acks(ack_t, 0, false, Some(0), SpaceId::Data);

    let w_before = c.window();
    assert!(c.metrics().pacing_rate.is_some());
    assert_eq!(c.min_rtt(), Some(Duration::from_millis(40)));
    assert_eq!(c.queueing_delay(), Duration::ZERO);
    assert!(c.target_queueing_delay() >= Duration::from_millis(2));
    assert_eq!(c.velocity(), 1);
    assert_eq!(c.estimate().jitter_us, Some(2000));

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
    assert_eq!(c.window(), u64::from(COPA_V5_MIN_CWND_PKTS) * 1200);
    assert!(c.in_slow_start());
}

#[test]
fn controller_factory_presets_clone_box_and_mtu_update() {
    let t0 = Instant::now();
    for (cfg, exp_ms) in [
        (CopaAutoV5Config::default(), true),
        (CopaAutoV5Config::copa_auto_v5_nc(), false),
    ] {
        assert_eq!(cfg.mode_switching, exp_ms);
        let ctrl = Arc::new(cfg).build(t0, 1200);
        let cloned = ctrl.clone_box();
        let down = cloned
            .into_any()
            .downcast::<CopaAutoV5>()
            .expect("CopaAutoV5");
        assert_eq!(down.estimate().phase, CopaAutoV5Phase::Cruise);
        assert_eq!(down.estimate().jitter_us, None);
    }

    let mut c = CopaAutoV5::new(Arc::new(CopaAutoV5Config::default()), t0, 1200);
    c.on_congestion_event(t0, t0, true, false, 1200, 0, SpaceId::Data);
    assert_eq!(c.window(), u64::from(COPA_V5_MIN_CWND_PKTS) * 1200);
    c.on_mtu_update(1500);
    assert_eq!(c.window(), u64::from(COPA_V5_MIN_CWND_PKTS) * 1500);
    assert_eq!(c.initial_window(), CopaAutoV5Config::default().initial_window);
    assert!(!c.is_competitive());
}
