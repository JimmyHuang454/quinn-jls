//! Unit tests for `copa-auto-v3` (ported from `test_v3.c` plus math, rate sampler, and
//! [`Controller`] integration tests).

use super::core::{
    COPA_V3_DELTA_INIT_Q20, COPA_V3_DELTA_MAX_Q20, CopaV3Cfg, CopaV3State,
};
use super::math::{
    COPA_Q16_ONE, copa_exp_q16, copa_ln_ratio_q16, copa_target_dq_us,
};
use super::rate_sampler::RateSampler;
use super::*;

fn cfg_for(variant: CopaAutoV3Variant, mode_switching: bool, jitter_us: i32) -> CopaV3Cfg {
    CopaV3Cfg {
        variant,
        mode_switching,
        jitter_us,
        theta_milli: 500,
        init_delta_q20: COPA_V3_DELTA_INIT_Q20,
    }
}

#[test]
fn loss_insensitivity() {
    for variant in [
        CopaAutoV3Variant::ProbeBw,
        CopaAutoV3Variant::Diffusion,
        CopaAutoV3Variant::Hybrid,
    ] {
        let mut st = CopaV3State::new(cfg_for(variant, true, 2000), 1_000_000, 20);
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
}

#[test]
fn v3a_unbiased_trimmed_mean() {
    let mut st = CopaV3State::new(cfg_for(CopaAutoV3Variant::ProbeBw, false, 0), 0, 20);
    for s in [
        1_000_000u64,
        6_000_000,
        2_000_000,
        5_000_000,
        3_000_000,
        4_000_000,
    ] {
        st.record_mu_sample(s);
    }
    assert_eq!(st.mu_hat_bps, 3_500_000);

    st.record_mu_sample(12_000_000);
    st.record_mu_sample(12_000_000);
    assert_eq!(st.mu_hat_bps, 12_000_000);
}

#[test]
fn v3b_diffusion_recovery_and_outlier_rejection() {
    let mut st = CopaV3State::new(cfg_for(CopaAutoV3Variant::Diffusion, false, 3000), 0, 20);

    let mut seed = 12_345u32;
    let mut w_us = 30_000.0_f64;
    for idx in 1..=80u64 {
        seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        let u1 = (((seed >> 16) & 0x7fff) as f64 / 32_768.0).max(1e-6);
        seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        let u2 = ((seed >> 16) & 0x7fff) as f64 / 32_768.0;
        let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
        w_us += z * 3162.28;
        if w_us < 10_000.0 {
            w_us = 10_000.0 + (w_us - 10_000.0).abs();
        }
        if w_us > 60_000.0 {
            w_us = 60_000.0 - (w_us - 60_000.0).abs();
        }
        let mut raw_dq = (w_us + 3000.0) as u32;
        if idx == 50 {
            raw_dq += 180_000;
        }
        st.diff_push_bin(idx, raw_dq, 1000);
    }

    let vw_us = st.compute_diffusion_vw().expect("valid diffusion vw");
    assert!(
        (200..=1200).contains(&vw_us),
        "expected vw_us in [200, 1200], got {vw_us}"
    );
}

#[test]
fn dd1_wired_stays_at_delta_half() {
    for variant in [
        CopaAutoV3Variant::ProbeBw,
        CopaAutoV3Variant::Diffusion,
        CopaAutoV3Variant::Hybrid,
    ] {
        let mut st = CopaV3State::new(cfg_for(variant, true, -1), 100_000, 10);
        let mut t_us = 100_000u64;
        let link_bps = 6_250_000u64;
        let mss = 1448u32;
        let mut pipe = [360_000u64; 20];

        for step in 0..6000usize {
            t_us += 2000;
            let pace = st.pacing_rate_bps(mss);
            let cwnd_pkts = st.cwnd_q10 >> 10;
            let cwnd_rate = (cwnd_pkts * u64::from(mss) * 1_000_000) / 40_000;
            let send_now = if pace > 0 && pace < cwnd_rate {
                pace
            } else {
                cwnd_rate
            };
            let arr_rate = pipe[step % 20];
            pipe[step % 20] = send_now;
            let deliv = arr_rate.min(link_bps);
            let q_us = if arr_rate > link_bps {
                (((arr_rate - link_bps) * 20_000) / link_bps).min(15_000)
            } else {
                150
            };
            st.on_ack(
                None,
                t_us,
                40_000 + q_us,
                40_000 + q_us,
                2,
                mss,
                deliv,
                false,
                false,
            );
        }

        assert!(st.has_jitter);
        assert!(st.jitter_us <= 1500, "variant {variant:?}: j={}", st.jitter_us);
        assert!(st.k_us <= 100, "variant {variant:?}: k={}", st.k_us);
        assert!(
            st.delta_q20 >= 419_430,
            "variant {variant:?}: delta_q20={}",
            st.delta_q20
        );
    }
}

#[test]
fn wireless_jitter_and_burst_adaptation() {
    for variant in [
        CopaAutoV3Variant::ProbeBw,
        CopaAutoV3Variant::Diffusion,
        CopaAutoV3Variant::Hybrid,
    ] {
        let mut st = CopaV3State::new(cfg_for(variant, false, -1), 100_000, 10);
        let mut t_us = 100_000u64;
        let mss = 1448u32;
        let mut q_bytes = 0.0_f64;
        let mut pipe = [320_000.0_f64; 23];

        for step in 0..8000usize {
            t_us += 2000;
            let phase = t_us as f64 / 100_000.0;
            let cap_bps = (5_000_000.0 * (1.0 + 0.5 * (phase * 1.7).sin() + 0.25 * (phase * 3.1).cos()))
                .max(1_000_000.0);

            let pace = st.pacing_rate_bps(mss);
            let cwnd_pkts = st.cwnd_q10 >> 10;
            let cwnd_rate = (cwnd_pkts * u64::from(mss) * 1_000_000) / 46_000;
            let send_now = (if pace > 0 && pace < cwnd_rate {
                pace
            } else {
                cwnd_rate
            } as f64)
                .min(15_000_000.0);
            let arr_bps = pipe[step % 23];
            pipe[step % 23] = send_now;

            q_bytes = (q_bytes + (arr_bps - cap_bps) * 0.002).clamp(0.0, 500_000.0);
            let deliv_bps = if q_bytes > 0.0 {
                cap_bps
            } else {
                arr_bps.min(cap_bps)
            };
            let q_us = (q_bytes * 1e6 / 5_000_000.0) as u64;
            let jit = if step.is_multiple_of(40) { 0 } else { 6000 };
            let rtt = 40_000 + jit + q_us;
            st.on_ack(None, t_us, rtt, rtt, 2, mss, deliv_bps as u64, false, false);
        }

        assert!(st.has_jitter);
        assert!(
            (3000..=10_000).contains(&st.jitter_us),
            "variant {variant:?}: j={}",
            st.jitter_us
        );
        assert!(st.k_us > 50, "variant {variant:?}: k={}", st.k_us);
        assert!(st.dq_target_us > st.jitter_us + 1000);
        assert!(
            st.delta_q20 < 200_000,
            "variant {variant:?}: delta_q20={}",
            st.delta_q20
        );
    }
}

#[test]
fn base_rtt_handover_jump() {
    for variant in [
        CopaAutoV3Variant::ProbeBw,
        CopaAutoV3Variant::Diffusion,
        CopaAutoV3Variant::Hybrid,
    ] {
        let mut st = CopaV3State::new(cfg_for(variant, true, -1), 100_000, 20);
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
        assert!(
            (75_000..=85_000).contains(&st.base_rtt_us),
            "variant {variant:?}: base_rtt_us={}",
            st.base_rtt_us
        );
    }
}

#[test]
fn v3_hybrid_idle_wakeup_safety_gate() {
    // Case A: after 1.5 s idle, link stays good -> ProbeUp MUST fire
    {
        let mut st = CopaV3State::new(cfg_for(CopaAutoV3Variant::Hybrid, false, 2000), 100_000, 20);
        st.slow_start = false;
        st.bw_ewma_bps = 5_000_000;
        st.on_ack(None, 200_000, 40_000, 40_000, 2, 1448, 5_000_000, false, false);

        let mut t_us = 1_700_000u64;
        let mut probed = false;
        for _ in 0..40 {
            t_us += 4000;
            st.on_ack(None, t_us, 40_500, 40_500, 2, 1448, 5_000_000, false, false);
            if st.phase == CopaAutoV3Phase::ProbeUp {
                probed = true;
                break;
            }
        }
        assert!(probed);
    }

    // Case B: after 1.5 s idle, link degraded -> NO ProbeUp
    {
        let mut st = CopaV3State::new(cfg_for(CopaAutoV3Variant::Hybrid, false, 2000), 100_000, 20);
        st.slow_start = false;
        st.bw_ewma_bps = 5_000_000;
        st.on_ack(None, 200_000, 40_000, 40_000, 2, 1448, 5_000_000, false, false);

        let mut t_us = 1_700_000u64;
        let mut probed = false;
        for _ in 0..40 {
            t_us += 4000;
            st.on_ack(None, t_us, 60_000, 60_000, 2, 1448, 1_500_000, false, false);
            if st.phase == CopaAutoV3Phase::ProbeUp {
                probed = true;
            }
        }
        assert!(!probed);
        assert!(!st.idle_wakeup_pending);
    }
}

#[test]
fn v3_hybrid_j_jump_anti_starvation() {
    let mut st = CopaV3State::new(cfg_for(CopaAutoV3Variant::Hybrid, true, -1), 100_000, 80);
    st.slow_start = false;
    st.first_empty_done = true;
    st.has_jitter = true;
    st.jitter_us = 2000;
    st.base_rtt_us = 20_000;
    st.peak_bdp_q10 = 100 << 10;
    st.bw_ewma_bps = 6_000_000;
    st.recent_cwnd_max.reset(100_000, 80 << 10);

    st.cwnd_q10 = 14 << 10;
    let mut t_us = 200_000u64;
    let mut triggered_empty = false;
    for i in 0..200 {
        t_us += 4000;
        let rtt = if i % 12 == 0 { 20_000 } else { 32_000 };
        st.on_ack(None, t_us, rtt, 30_000, 2, 1448, 4_000_000, false, false);
        if st.phase == CopaAutoV3Phase::ProbeEmpty {
            triggered_empty = true;
        }
    }
    assert!(triggered_empty);
    assert!(st.jitter_us >= 5000);
    assert!(st.delta_q20 <= 157_286);
}

#[test]
fn math_ln_exp_target_dq_accuracy() {
    for &(num, den) in &[(3u64, 1u64), (1, 4), (100, 37), (1_000_000, 1)] {
        let exact = (num as f64 / den as f64).ln();
        let approx = copa_ln_ratio_q16(num, den) as f64 / COPA_Q16_ONE as f64;
        assert!(
            (exact - approx).abs() < 1e-3,
            "ln({num}/{den}): exact={exact}, approx={approx}"
        );
    }

    for &x in &[-3.5_f64, -0.5, 0.0, 0.75, 4.0] {
        let exact = x.exp();
        let approx = copa_exp_q16((x * COPA_Q16_ONE as f64) as i64) as f64 / COPA_Q16_ONE as f64;
        assert!(
            ((exact - approx) / exact).abs() < 5e-4,
            "exp({x}): exact={exact}, approx={approx}"
        );
    }

    for &theta_milli in &[200u32, 500, 900, 980] {
        let j = 2000u64;
        let k = 800u64;
        let r0 = 50_000u64;
        let dq = copa_target_dq_us(j, k, r0, theta_milli) as f64;

        let th = f64::from(theta_milli) / 1000.0;
        let a = 1.0 - 2.0 * th;
        let exact = j as f64
            + (2.0 * th * r0 as f64)
                / (a + (a * a + 4.0 * th * (1.0 - th) * (r0 as f64 / k as f64)).sqrt());
        assert!(
            ((dq - exact) / exact).abs() < 2e-3,
            "theta_milli={theta_milli}: dq={dq}, exact={exact}"
        );
    }
}

#[test]
fn rate_sampler_tracks_delivery_rate_and_app_limited() {
    let t0 = Instant::now();
    let mut sampler = RateSampler::default();
    let mss = 1200u64;

    // Continuous 1 pkt/ms stream (1.2 MB/s) over 60 ms with 40 ms RTT
    let mut next_ack = 0u64;
    let mut last_sample = Default::default();
    for t_ms in 0..=100u64 {
        let now = t0 + Duration::from_millis(t_ms);
        if t_ms < 60 {
            sampler.on_packet_sent(now, t_ms, mss);
        }
        if t_ms >= 40 && next_ack < 60 {
            sampler.on_packet_acked(now, next_ack, mss);
            last_sample = sampler.finish_ack_batch(now, false, Some(next_ack));
            next_ack += 1;
        }
    }
    assert!(
        (1_050_000..=1_350_000).contains(&last_sample.rate_bps),
        "rate_bps={}",
        last_sample.rate_bps
    );
    assert!(!last_sample.is_app_limited);

    // App-limited send marks the resulting sample app-limited
    sampler.on_app_limited(mss);
    sampler.on_packet_sent(t0 + Duration::from_millis(120), 60, mss);
    sampler.on_packet_acked(t0 + Duration::from_millis(160), 60, mss);
    let app_sample = sampler.finish_ack_batch(t0 + Duration::from_millis(160), false, Some(60));
    assert!(app_sample.is_app_limited);
}

#[test]
fn controller_loss_insensitivity_and_persistent_congestion() {
    let t0 = Instant::now();
    let mut cfg = CopaAutoV3Config::default();
    cfg.probe_epoch(Some(t0)).jitter_floor_ms(2.0);
    let mut c = CopaAutoV3::new(Arc::new(cfg), t0, 1200);
    let mut rtt = RttEstimator::new(Duration::from_millis(40));
    rtt.update(Duration::ZERO, Duration::from_millis(40));

    c.on_packet_sent(t0, 1200, 0, SpaceId::Data);
    c.on_ack(
        t0 + Duration::from_millis(40),
        t0,
        1200,
        0,
        SpaceId::Data,
        false,
        &rtt,
    );
    c.on_end_acks(
        t0 + Duration::from_millis(40),
        0,
        false,
        Some(0),
        SpaceId::Data,
    );
    let w_before = c.window();
    let d_before = c.delta();

    // Non-persistent congestion in default mode must be a complete no-op
    c.on_congestion_event(
        t0 + Duration::from_millis(50),
        t0 + Duration::from_millis(10),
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
    assert_eq!(c.window(), u64::from(COPA_V3_MIN_CWND_PKTS) * 1200);
    assert!(c.in_slow_start());
}

#[test]
fn controller_competitive_mode_loss_backoff_and_spurious_undo() {
    let t0 = Instant::now();
    let mut cfg = CopaAutoV3Config::default();
    cfg.probe_epoch(Some(t0)).jitter_floor_ms(0.0);
    let mut c = CopaAutoV3::new(Arc::new(cfg), t0, 1200);
    let mut rtt = RttEstimator::new(Duration::from_millis(40));
    rtt.update(Duration::ZERO, Duration::from_millis(40));

    // Seed base RTT = 40 ms, then feed persistent 80 ms queue for >10 SRTTs (within 600 ms
    // handover window so recent_rtt_min stays anchored at 40 ms)
    let start = t0 + Duration::from_millis(100);
    for step in 0..24u64 {
        let now = start + Duration::from_millis(step * 25);
        let sample = if step == 0 {
            Duration::from_millis(40)
        } else {
            Duration::from_millis(80)
        };
        c.on_packet_sent(now - sample, 1200, step, SpaceId::Data);
        c.on_ack(
            now,
            now - sample,
            1200,
            step,
            SpaceId::Data,
            false,
            &rtt,
        );
        c.on_end_acks(now, 12_000, false, Some(step), SpaceId::Data);
    }
    assert!(c.is_competitive());
    let delta_before = c.delta();
    assert!(delta_before < 0.4, "delta_before={delta_before}");

    let loss_t = start + Duration::from_millis(580);
    c.on_congestion_event(loss_t, loss_t, false, false, 1200, 24, SpaceId::Data);
    assert!(
        (c.delta() - (delta_before * 2.0).min(0.5)).abs() < 1e-4,
        "after loss delta={}, before={delta_before}",
        c.delta()
    );
    // Same RTT backoff is suppressed
    c.on_congestion_event(
        loss_t + Duration::from_millis(5),
        loss_t,
        false,
        false,
        1200,
        25,
        SpaceId::Data,
    );
    assert!((c.delta() - (delta_before * 2.0).min(0.5)).abs() < 1e-4);

    // Spurious loss restores pre-backoff delta
    c.on_spurious_congestion_event();
    assert!((c.delta() - delta_before).abs() < 1e-6);
}

#[test]
fn controller_factory_presets_clone_box_and_mtu_update() {
    let t0 = Instant::now();
    for (cfg, exp_var, exp_ms) in [
        (CopaAutoV3Config::default(), CopaAutoV3Variant::Hybrid, true),
        (
            CopaAutoV3Config::copa_auto_v3_nc(),
            CopaAutoV3Variant::Hybrid,
            false,
        ),
        (
            CopaAutoV3Config::copa_auto_v3a(),
            CopaAutoV3Variant::ProbeBw,
            true,
        ),
        (
            CopaAutoV3Config::copa_auto_v3a_nc(),
            CopaAutoV3Variant::ProbeBw,
            false,
        ),
        (
            CopaAutoV3Config::copa_auto_v3b(),
            CopaAutoV3Variant::Diffusion,
            true,
        ),
        (
            CopaAutoV3Config::copa_auto_v3b_nc(),
            CopaAutoV3Variant::Diffusion,
            false,
        ),
    ] {
        assert_eq!(cfg.variant, exp_var);
        assert_eq!(cfg.mode_switching, exp_ms);
        let ctrl = Arc::new(cfg).build(t0, 1200);
        let cloned = ctrl.clone_box();
        let down = cloned.into_any().downcast::<CopaAutoV3>().expect("CopaAutoV3");
        assert!((down.delta() - 0.5).abs() < 1e-5);
        assert_eq!(
            down.estimate().phase,
            CopaAutoV3Phase::Cruise
        );
    }

    let mut c = CopaAutoV3::new(Arc::new(CopaAutoV3Config::default()), t0, 1200);
    c.on_congestion_event(t0, t0, true, false, 1200, 0, SpaceId::Data);
    assert_eq!(c.window(), u64::from(COPA_V3_MIN_CWND_PKTS) * 1200);
    c.on_mtu_update(1500);
    assert_eq!(c.window(), u64::from(COPA_V3_MIN_CWND_PKTS) * 1500);
    assert_eq!(c.initial_window(), CopaAutoV3Config::default().initial_window);
    assert_eq!(
        COPA_V3_DELTA_MAX_Q20,
        524_288
    );
}
