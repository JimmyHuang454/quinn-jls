//! Scenario tests on the bottleneck simulator
//!
//! Variants follow the delta trade-off paper: `Copa` / `Copa-NC` have a fixed delta with the
//! competitive mode on / off; `copa-auto-v3` / `copa-auto-v3-NC` choose delta online. Bounds leave
//! a margin around the values the simulator gives today, so they catch regressions without being
//! tied to the exact numbers.

use super::sim::*;
use super::*;
use crate::congestion::{
    BbrConfig, CopaAutoV3Estimate, CopaAutoV3Variant, CubicConfig, NewRenoConfig,
};

fn secs(n: u64) -> Duration {
    Duration::from_secs(n)
}

fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

const BASE_RTT: Duration = Duration::from_millis(40);

fn copa_nc(delta: f64) -> CopaConfig {
    let mut c = CopaConfig::copa_nc();
    c.delta(delta);
    c
}

/// Packets per second of a throughput in bits per second
fn packets(bps: f64) -> f64 {
    bps / 8.0 / MTU as f64
}

fn run_one(link: Link, config: CopaConfig, duration: Duration, warmup: Duration) -> Report {
    Sim::new(link, flows(vec![Source::copa(config)])).run(duration, warmup)
}

/// eq:copa-fp: at equilibrium lambda * d_q = 1 / delta, with Copa's own d_q estimate
#[test]
fn s1_equilibrium_matches_fixed_point() {
    for (mbps, delta) in [
        (2.4, 0.1),
        (2.4, 0.25),
        (2.4, 0.5),
        (12.0, 0.1),
        (12.0, 0.5),
    ] {
        let r = run_one(Link::new(mbps, BASE_RTT), copa_nc(delta), secs(30), secs(5));
        let fixed_point = packets(r.throughput[0]) * r.copa_dq[0] * delta;
        assert!(r.utilization > 0.98, "{mbps} Mbit/s, delta {delta}: {r:?}");
        assert!(
            (0.75..1.25).contains(&fixed_point),
            "{mbps} Mbit/s, delta {delta}: lambda dq delta = {fixed_point}"
        );
    }
}

/// delta is the trade-off knob: smaller delta, more queueing
#[test]
fn s2_queueing_grows_as_delta_shrinks() {
    let queue =
        |delta| run_one(Link::new(12.0, BASE_RTT), copa_nc(delta), secs(30), secs(5)).mean_queueing;
    let q: Vec<f64> = [1.0, 0.5, 0.25, 0.1].into_iter().map(queue).collect();
    assert!(q.windows(2).all(|w| w[0] < w[1]), "{q:?}");
}

/// n Copa flows: equal shares, and a standing queue of about n / delta packets
#[test]
fn s3_flows_share_fairly() {
    for n in [2usize, 4] {
        let sources = (0..n)
            .map(|_| Source::copa(CopaConfig::copa_nc()))
            .collect();
        let r = Sim::new(Link::new(12.0, BASE_RTT), flows(sources)).run(secs(30), secs(10));
        assert!(r.jain(0..n) > 0.99, "n = {n}: {r:?}");
        assert!(r.utilization > 0.98, "n = {n}: {r:?}");
        let total: f64 = r.throughput.iter().map(|&t| packets(t)).sum();
        let fixed_point = total * r.copa_dq[0] * 0.5 / n as f64;
        assert!(
            (0.75..1.25).contains(&fixed_point),
            "n = {n}: {fixed_point}"
        );
    }

    // A late flow with the competitive mode on still gets its share
    let mut f = flows(vec![
        Source::copa(CopaConfig::default()),
        Source::copa(CopaConfig::default()),
    ]);
    f[1].start = secs(5);
    let r = Sim::new(Link::new(12.0, BASE_RTT), f).run(secs(40), secs(15));
    assert!(r.jain(0..2) > 0.95, "{r:?}");
}

/// Against a buffer-filling NewReno, the competitive mode keeps Copa from starving
#[test]
fn s4_competitive_mode_against_newreno() {
    let share = |config: CopaConfig| {
        let sources = vec![
            Source::copa(config),
            Source::other(NewRenoConfig::default()),
        ];
        let r = Sim::new(Link::new(12.0, BASE_RTT), flows(sources)).run(secs(60), secs(10));
        (r.throughput[0] / (r.throughput[0] + r.throughput[1]), r)
    };
    let (on, r) = share(CopaConfig::default());
    assert!(on > 0.3, "with mode switching: share {on}, {r:?}");
    assert!(r.competitive[0] > 0.5, "{r:?}");
    let (off, r) = share(CopaConfig::copa_nc());
    assert!(off < 0.1, "without mode switching: share {off}, {r:?}");
    assert_eq!(r.competitive[0], 0.0);
}

/// Capacity falls from 10 to 2 Mbit/s: Copa-NC converges to the new rate with a short queue
///
/// With the competitive mode on, the queue left by the drop keeps Copa in the competitive mode
/// (see the paper's conclusion on mode-switching misfires), so only Copa-NC is checked here.
#[test]
fn s5_capacity_drop() {
    let mut link = Link::new(10.0, BASE_RTT);
    link.rate.push((secs(15), 2e6));
    let r = run_one(link, CopaConfig::copa_nc(), secs(30), secs(20));
    assert!(r.utilization > 0.95, "{r:?}");
    assert!(r.mean_queueing < 0.02, "{r:?}");
}

/// A one-second outage: persistent congestion, slow start, then full rate again
#[test]
fn s6_recovers_from_outage() {
    for config in [CopaConfig::default(), CopaConfig::copa_nc()] {
        let mut link = Link::new(10.0, BASE_RTT);
        link.rate.push((secs(10), 0.0));
        link.rate.push((secs(11), 10e6));
        let mut sim = Sim::new(link, flows(vec![Source::copa(config)]));
        let r = sim.run(secs(20), secs(13));
        assert!(r.persistent[0] > 0, "{r:?}");
        assert!(r.utilization > 0.95, "{r:?}");
        // No window blow-up: 10 Mbit/s * 40 ms is about 42 packets
        assert!(r.max_window[0] < 200 * MTU, "{r:?}");
        let copa = sim.flows[0].source.as_copa().unwrap();
        assert!(!copa.in_slow_start());
    }
}

/// Delayed ACKs (every second packet, 25 ms timer) inflate per-packet RTT samples; the
/// RTT_standing filter must keep the queueing estimate and the rate unaffected
#[test]
fn s7_delayed_acks() {
    let run = |delayed_ack| {
        let mut link = Link::new(12.0, BASE_RTT);
        link.delayed_ack = delayed_ack;
        run_one(link, CopaConfig::default(), secs(30), secs(5))
    };
    let (plain, delayed) = (run(false), run(true));
    assert!(delayed.utilization > 0.97, "{delayed:?}");
    assert!(
        delayed.mean_queueing < 2.0 * plain.mean_queueing + 0.001,
        "{plain:?} {delayed:?}"
    );
}

/// Copa's own pacing rate (2 cwnd / RTT_standing) against quinn's default (1.25 cwnd / srtt)
#[test]
fn s8_pacing_rules_agree() {
    let run = |pacing| {
        let mut link = Link::new(12.0, BASE_RTT);
        link.pacing = pacing;
        run_one(link, CopaConfig::default(), secs(30), secs(5))
    };
    let (copa, quinn) = (run(Pacing::Controller), run(Pacing::Quinn));
    assert!(copa.utilization > 0.98 && quinn.utilization > 0.98);
    assert!((copa.mean_queueing - quinn.mean_queueing).abs() < 0.001);
}

/// Best power among fixed deltas with the competitive mode off
fn best_fixed_power(link: &dyn Fn() -> Link) -> f64 {
    [0.5, 0.25, 0.1, 0.05]
        .into_iter()
        .map(|delta| run_one(link(), copa_nc(delta), secs(80), secs(30)).power(0, BASE_RTT))
        .fold(0.0, f64::max)
}

fn run_auto_v3(link: Link, mode_switching: bool) -> (Report, CopaAutoV3Estimate) {
    let mut sim = Sim::new(link, flows(vec![Source::copa(CopaConfig::default())]));
    let epoch = sim.epoch();
    sim.set_copa_v3(0, copa_auto_v3(epoch, mode_switching));
    let r = sim.run(secs(80), secs(30));
    let est = sim.flows[0]
        .source
        .as_copa_v3()
        .unwrap()
        .estimate();
    (r, est)
}

/// Capacity changing every 500 ms, uniformly within +-40% (sigma 0.4)
fn variable_link() -> Link {
    let mut link = Link::new(12.0, BASE_RTT);
    link.rate.clear();
    let mut x = 7u64;
    for i in 0..200 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let u = (x >> 11) as f64 / (1u64 << 53) as f64;
        let factor = 1.0 + 0.4 * 3f64.sqrt() * (2.0 * u - 1.0);
        link.rate.push((ms(500 * i), 12e6 * factor));
    }
    link
}

/// copa-auto-v3 on one flow: sane estimates, d_q tracking d_q*, and power close to the best fixed
/// delta chosen after the fact
#[test]
fn c1_copa_auto_v3_single_flow() {
    let plain = || Link::new(12.0, BASE_RTT);
    let jitter = || {
        let mut link = Link::new(12.0, BASE_RTT);
        link.jitter = ms(10);
        link
    };
    for (name, link, min_util, min_ratio) in [
        ("constant", &plain as &dyn Fn() -> Link, 0.93, 0.8),
        ("jitter", &jitter, 0.93, 0.90),
        ("variable", &variable_link, 0.90, 0.80),
    ] {
        let best = best_fixed_power(link);
        for mode_switching in [true, false] {
            let (r, est) = run_auto_v3(link(), mode_switching);
            let ctx = format!("{name}, mode switching {mode_switching}: {r:?} {est:?}");
            let j_s = est.jitter_us.expect("jitter floor") as f64 / 1e6;
            assert!((0.0..0.025).contains(&j_s), "{ctx}");
            assert!(est.rho > 0.0 && est.rho <= 1.0, "{ctx}");
            assert!((0.001..=0.5).contains(&est.delta), "{ctx}");
            assert!(r.utilization > min_util, "{ctx}");
            let ratio = r.power(0, BASE_RTT) / best;
            assert!(ratio > min_ratio, "{ctx}: power ratio {ratio}");
        }
    }
}

/// copa-auto-v3-NC with 2 and 4 flows: aligned PROBE_EMPTY gives every flow a consistent jitter
/// floor, and AIMD on 1/delta keeps the shares fair
#[test]
fn c2_copa_auto_v3_multi_flow() {
    for n in [2usize, 4] {
        let sources = (0..n)
            .map(|_| Source::copa(CopaConfig::default()))
            .collect();
        let mut sim = Sim::new(Link::new(12.0, BASE_RTT), flows(sources));
        let epoch = sim.epoch();
        let shared = copa_auto_v3(epoch, false);
        for i in 0..n {
            sim.set_copa_v3(i, shared.clone());
        }
        let r = sim.run(secs(120), secs(30));
        assert!(r.utilization > 0.95, "n = {n}: {r:?}");
        let bound = if n == 2 { 0.85 } else { 0.80 };
        assert!(r.jain(0..n) > bound, "n = {n}: {r:?}");
        let floors: Vec<f64> = (0..n)
            .map(|i| {
                sim.flows[i]
                    .source
                    .as_copa_v3()
                    .unwrap()
                    .estimate()
                    .jitter_us
                    .unwrap() as f64
                    / 1e6
            })
            .collect();
        let spread = floors.iter().cloned().fold(f64::MIN, f64::max)
            - floors.iter().cloned().fold(f64::MAX, f64::min);
        assert!(spread < 0.002, "n = {n}: jitter floors {floors:?}");
    }
}

/// Unresponsive on/off background traffic: copa-auto-v3 adapts and fills the capacity left by CBR
#[test]
fn c3_copa_auto_v3_with_background() {
    for mode_switching in [true, false] {
        let sources = vec![
            Source::copa(CopaConfig::default()),
            Source::Cbr {
                bps: 4e6,
                on: secs(1),
                off: secs(1),
            },
        ];
        let mut sim = Sim::new(Link::new(12.0, BASE_RTT), flows(sources));
        let epoch = sim.epoch();
        sim.set_copa_v3(0, copa_auto_v3(epoch, mode_switching));
        let r = sim.run(secs(80), secs(30));
        assert!(r.utilization > 0.93, "{r:?}");
        assert!(r.throughput[0] > 9e6, "{r:?}");
    }
}

/// copa-auto-v3 against NewReno: delay-only competitive mode takes over and keeps its share
#[test]
fn c4_copa_auto_v3_against_newreno() {
    let run = |mode_switching: bool| {
        let link = Link::new(12.0, BASE_RTT);
        let sources = vec![
            Source::copa(CopaConfig::default()),
            Source::other(NewRenoConfig::default()),
        ];
        let mut sim = Sim::new(link, flows(sources));
        let epoch = sim.epoch();
        sim.set_copa_v3(0, copa_auto_v3(epoch, mode_switching));
        let r = sim.run(secs(80), secs(30));
        let share = r.throughput[0] / (r.throughput[0] + r.throughput[1]);
        (share, r)
    };
    let (share_on, r_on) = run(true);
    assert!(r_on.competitive[0] > 0.25, "{r_on:?}");
    assert!(share_on > 0.10, "share {share_on}: {r_on:?}");
    let (share_off, r_off) = run(false);
    assert_eq!(r_off.competitive[0], 0.0, "{r_off:?}");
    assert!(
        share_on > share_off,
        "competitive share {share_on} should exceed NC share {share_off}"
    );
}

/// On a 5G-like link with bursty scheduling jitter, copa-auto-v3 avoids zero-throughput dips and
/// sustains high utilization
#[test]
fn c5_copa_auto_v3_jittery_5g_no_zero_dips() {
    let mut sim = Sim::new(
        jittery_5g(),
        flows(vec![Source::copa(CopaConfig::default())]),
    );
    let epoch = sim.epoch();
    sim.set_copa_v3(0, copa_auto_v3(epoch, false));
    let r = sim.run(secs(140), secs(20));
    let est = sim.flows[0].source.as_copa_v3().unwrap().estimate();
    assert!(est.jitter_us.is_some(), "{est:?}");
    let min1s = r.per_second[0].iter().cloned().fold(f64::MAX, f64::min);
    assert!(
        min1s > 15e6,
        "expected smooth 5G goodput without collapses, min1s={min1s:.0}, r={r:?}"
    );
    assert!(r.utilization > 0.85, "{r:?}");
}

/// Default mode is 100% loss-insensitive: 1% random loss must not collapse throughput or enter
/// competitive mode
#[test]
fn c6_copa_auto_v3_random_loss_insensitive() {
    let mut link = Link::new(12.0, BASE_RTT);
    link.random_loss = 0.01;
    let mut sim = Sim::new(link, flows(vec![Source::copa(CopaConfig::default())]));
    let epoch = sim.epoch();
    sim.set_copa_v3(0, copa_auto_v3(epoch, true));
    let r = sim.run(secs(60), secs(15));
    assert!(r.utilization > 0.85, "{r:?}");
    assert_eq!(r.competitive[0], 0.0, "{r:?}");
}

/// Satellite handover RTT plateau jump: PROBE_EMPTY lifts R0 promptly
#[test]
fn c7_copa_auto_v3_handover_rtt_jump() {
    let mut link = Link::new(20.0, ms(35));
    link.rtt_schedule = vec![(Duration::ZERO, ms(35)), (secs(12), ms(80))];
    let mut sim = Sim::new(link, flows(vec![Source::copa(CopaConfig::default())]));
    let epoch = sim.epoch();
    sim.set_copa_v3(0, copa_auto_v3(epoch, true));
    let r = sim.run(secs(30), secs(15));
    let base_rtt = sim.flows[0].source.as_copa_v3().unwrap().min_rtt().unwrap();
    assert!(
        base_rtt >= ms(72) && base_rtt <= ms(88),
        "expected base_rtt near 80 ms, got {base_rtt:?}"
    );
    assert!(r.utilization > 0.85, "{r:?}");
}

/// All three v3 variants (Hybrid, ProbeBw, Diffusion) and fixed jitter_floor_ms work end-to-end
#[test]
fn c8_copa_auto_v3_variants_and_fixed_jitter() {
    for variant in [
        CopaAutoV3Variant::Hybrid,
        CopaAutoV3Variant::ProbeBw,
        CopaAutoV3Variant::Diffusion,
    ] {
        let mut link = Link::new(12.0, BASE_RTT);
        link.jitter = ms(6);
        let mut sim = Sim::new(link, flows(vec![Source::copa(CopaConfig::default())]));
        let epoch = sim.epoch();
        let mut cfg = copa_auto_v3(epoch, false);
        cfg.variant(variant).jitter_floor_ms(3.0);
        sim.set_copa_v3(0, cfg);
        let r = sim.run(secs(60), secs(15));
        let est = sim.flows[0].source.as_copa_v3().unwrap().estimate();
        assert_eq!(est.jitter_us, Some(3000));
        assert!(r.utilization > 0.88, "{variant:?}: {r:?} {est:?}");
    }
}

/// A 5G-like uplink: 40 Mbit/s, 50 ms base RTT, up to 16 ms of extra one-way delay held for 20 ms
/// (scheduling and radio conditions)
fn jittery_5g() -> Link {
    let mut link = Link::new(40.0, ms(50));
    link.jitter = ms(16);
    link.jitter_hold = Some(ms(20));
    link
}

fn starlink_link(handover_plateaus: bool) -> (Link, Duration) {
    let mut link = Link::new(375.0, ms(60));
    link.buffer = 75 * 1024 * 1024;
    link.random_loss = 0.0001;
    link.rate.clear();
    let mut x = 2025u64;
    for i in 0..240 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let u = (x >> 11) as f64 / (1u64 << 53) as f64;
        // ~240..440 Mbit/s around 375 Mbit/s mean
        let rate_mbps = 260.0 + 180.0 * u;
        link.rate.push((ms(500 * i), rate_mbps * 1e6));
    }
    if handover_plateaus {
        // 15 s satellite passes: propagation base RTT ramps/steps between ~50 ms and ~95 ms
        let mut sched = Vec::new();
        for k in 0..24 {
            let phase = k % 3;
            let rtt = match phase {
                0 => ms(55),
                1 => ms(75),
                _ => ms(95),
            };
            sched.push((secs(5 * k), rtt));
        }
        link.rtt_schedule = sched;
        (link, ms(75))
    } else {
        // 26..60 ms base with periodic 1.5 s handover spikes every 15 s
        let mut sched = vec![(Duration::ZERO, ms(60))];
        for k in 1..8 {
            sched.push((secs(15 * k), ms(120)));
            sched.push((secs(15 * k) + ms(1500), ms(60)));
        }
        link.rtt_schedule = sched;
        (link, ms(66))
    }
}

#[test]
#[ignore]
fn starlink_downlink_diagnostic() {
    for (name, handover) in [("starlink_spikes", false), ("starlink_handover", true)] {
        for n in [1usize, 4] {
            let (l, norm_r0) = starlink_link(handover);
            // Reference: optimal fixed delta=0.005 (NC), copa-auto, copa-auto-NC
            for (label, auto_on, mode_sw, fixed_delta) in [
                ("fixed_0.005_nc", false, false, 0.005),
                ("copa_auto_v3", true, true, 0.1),
                ("copa_auto_v3_nc", true, false, 0.1),
            ] {
                let mut sim = Sim::new(
                    l.clone(),
                    flows((0..n).map(|_| Source::copa(CopaConfig::default())).collect()),
                );
                let epoch = sim.epoch();
                let shared_v3 = copa_auto_v3(epoch, mode_sw);
                for i in 0..n {
                    if auto_on {
                        sim.set_copa_v3(i, shared_v3.clone());
                    } else {
                        sim.set_copa(i, copa_nc(fixed_delta));
                    }
                }
                let r = sim.run(secs(120), secs(5));
                let est = sim.flows[0].source.as_copa_v3().map(|c| c.estimate());
                let rtt = norm_r0.as_secs_f64() + r.mean_queueing;
                let norm_pwr = r.utilization / (rtt / norm_r0.as_secs_f64());
                println!(
                    "{name:<18} n={n} {label:<14}: util={:.3} q={:.2}ms comp={:.3} delta={:.4} pwr={:.3} jain={:.3} est={est:?}",
                    r.utilization,
                    r.mean_queueing * 1e3,
                    r.competitive[0],
                    r.copa_delta[0],
                    norm_pwr,
                    r.jain(0..n),
                );
            }
        }
    }
}

fn load_mahimahi_pkt_trace(path: &str, base_rtt: Duration, buffer: u64, duration_s: u64) -> Link {
    let content = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed to read trace {path}: {e}"));
    let mut stamps_ms: Vec<u64> = content
        .lines()
        .filter_map(|l| l.trim().parse::<u64>().ok())
        .collect();
    assert!(!stamps_ms.is_empty(), "empty trace {path}");
    stamps_ms.sort_unstable();
    let trace_dur_ms = (*stamps_ms.last().unwrap()).max(1);
    let bin_ms = 50u64;
    let total_ms = duration_s * 1000;
    let num_bins = (total_ms / bin_ms) as usize;
    let mut bins = vec![0u64; num_bins];
    let wraps = (total_ms / trace_dur_ms) + 2;
    for w in 0..wraps {
        let base = w * trace_dur_ms;
        if base >= total_ms {
            break;
        }
        for &ts in &stamps_ms {
            let t = base + ts;
            if t >= total_ms {
                break;
            }
            bins[(t / bin_ms) as usize] += 1;
        }
    }
    let mut link = Link::new(12.0, base_rtt);
    link.buffer = buffer;
    link.rate.clear();
    for (idx, &pkts) in bins.iter().enumerate() {
        // 1500 bytes = 12000 bits per delivery opportunity
        let bps = (pkts as f64 * 12_000.0) / (bin_ms as f64 * 1e-3);
        link.rate.push((ms(idx as u64 * bin_ms), bps));
    }
    link
}

fn load_lumos5g_trace(path: &str, base_rtt: Duration, buffer: u64, duration_s: u64) -> Link {
    let content = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed to read Lumos5G trace {path}: {e}"));
    let mut samples: Vec<(f64, f64)> = Vec::new();
    for line in content.lines() {
        let mut parts = line.split_whitespace();
        if let (Some(t), Some(mbps)) = (
            parts.next().and_then(|s| s.parse::<f64>().ok()),
            parts.next().and_then(|s| s.parse::<f64>().ok()),
        ) {
            samples.push((t, mbps));
        }
    }
    assert!(!samples.is_empty(), "empty Lumos5G trace {path}");
    let span = samples.last().unwrap().0.max(1.0);
    let mut link = Link::new(40.0, base_rtt);
    link.buffer = buffer;
    link.rate.clear();
    let wraps = (duration_s as f64 / span).ceil() as usize + 1;
    let mut prev_t = 0.0;
    for w in 0..wraps {
        let offset = w as f64 * span;
        prev_t = offset;
        for &(end_t, mbps) in &samples {
            let start_s = prev_t;
            prev_t = offset + end_t;
            if start_s >= duration_s as f64 {
                break;
            }
            link.rate
                .push((Duration::from_secs_f64(start_s), (mbps * 1e6).max(1e5)));
        }
    }
    let _ = prev_t;
    link
}

fn load_leocc_trace(bw_path: &str, delay_path: &str, buffer: u64, duration_s: u64) -> Link {
    let mut link = load_mahimahi_pkt_trace(bw_path, ms(40), buffer, duration_s);
    link.random_loss = 0.0001;
    let delay_str = std::fs::read_to_string(delay_path)
        .unwrap_or_else(|e| panic!("failed to read LeoCC delay {delay_path}: {e}"));
    let delays: Vec<u64> = delay_str
        .lines()
        .filter_map(|l| l.trim().parse::<u64>().ok())
        .collect();
    if !delays.is_empty() {
        // Each delay sample is 10 ms one-way addition above 20 ms base RTT
        let mut sched = Vec::new();
        let total_steps = (duration_s * 100) as usize;
        for step in (0..total_steps).step_by(5) {
            let d = delays[step % delays.len()];
            let rtt = ms(20 + 2 * d);
            if sched.last().map_or(true, |&(_, last)| last != rtt) {
                sched.push((ms(step as u64 * 10), rtt));
            }
        }
        link.rtt_schedule = sched;
    }
    link
}

fn load_mortise_app_wk(path: &str) -> Vec<(Duration, u64)> {
    let content = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed to read workload {path}: {e}"));
    content
        .lines()
        .filter_map(|line| {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                return None;
            }
            let mut it = trimmed.split_whitespace();
            let gap = it.next()?.parse::<u64>().ok()?;
            let size = it.next()?.parse::<u64>().ok()?;
            Some((ms(gap), size))
        })
        .collect()
}

fn interp_cdf(cdf: &[(f64, u64)], u: f64) -> u64 {
    if u <= cdf[0].0 {
        return cdf[0].1;
    }
    for w in cdf.windows(2) {
        let (p0, v0) = w[0];
        let (p1, v1) = w[1];
        if u <= p1 {
            let frac = (u - p0) / (p1 - p0).max(1e-9);
            return (v0 as f64 + frac * (v1 as f64 - v0 as f64)).round() as u64;
        }
    }
    cdf.last().unwrap().1
}

/// DCTCP Web Search workload (Alizadeh et al., SIGCOMM '10) scaled for wireless link evaluation
fn dctcp_web_search_workload() -> Vec<(Duration, u64)> {
    const CDF: &[(f64, u64)] = &[
        (0.00, 6 * 1024),
        (0.15, 13 * 1024),
        (0.20, 19 * 1024),
        (0.30, 33 * 1024),
        (0.53, 53 * 1024),
        (0.60, 133 * 1024),
        (0.70, 380 * 1024),
        (0.80, 750 * 1024),
        (0.90, 1400 * 1024),
        (0.97, 2200 * 1024),
        (1.00, 3200 * 1024),
    ];
    let mut x = 0xDCDC_2010_u64;
    let mut next_u = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..80)
        .map(|i| {
            let u_size = next_u();
            let u_gap = next_u();
            let gap_ms = if i == 0 || u_gap < 0.25 {
                0
            } else {
                (300.0 + 2400.0 * u_gap) as u64
            };
            (ms(gap_ms), interp_cdf(CDF, u_size))
        })
        .collect()
}

/// VL2 Data Mining workload (Greenberg et al., SIGCOMM '09): 80% short RPC/query + 20% large
fn vl2_datamining_workload() -> Vec<(Duration, u64)> {
    const CDF: &[(f64, u64)] = &[
        (0.00, 2 * 1024),
        (0.50, 12 * 1024),
        (0.80, 80 * 1024),
        (0.85, 250 * 1024),
        (0.90, 600 * 1024),
        (0.95, 1500 * 1024),
        (1.00, 3000 * 1024),
    ];
    let mut x = 0x564C_3209_u64;
    let mut next_u = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..80)
        .map(|i| {
            let u_size = next_u();
            let u_gap = next_u();
            let gap_ms = if i == 0 || u_gap < 0.30 {
                0
            } else {
                (200.0 + 2000.0 * u_gap) as u64
            };
            (ms(gap_ms), interp_cdf(CDF, u_size))
        })
        .collect()
}

/// Interactive HTTP/3 Web PageLoad burst workload (20 page views x 4 burst objects)
fn web_pageload_workload() -> Vec<(Duration, u64)> {
    let objs = [18 * 1024, 54 * 1024, 180 * 1024, 720 * 1024];
    let mut out = Vec::with_capacity(80);
    for p in 0..20 {
        for (k, &sz) in objs.iter().enumerate() {
            let gap = if p == 0 && k == 0 {
                ms(0)
            } else if k == 0 {
                ms(2500)
            } else {
                ms(20)
            };
            out.push((gap, sz));
        }
    }
    out
}

#[derive(Default)]
struct RctSummary {
    planned: usize,
    completed: usize,
    within_1s: usize,
    within_5s: usize,
    mean_ms: f64,
    p50_ms: f64,
    p90_ms: f64,
    p95_ms: f64,
    small_p95_ms: f64,
    med_p95_ms: f64,
    large_p95_ms: f64,
}

fn summarize_rct(reqs: &[RequestTiming], cutoff: Duration) -> RctSummary {
    let planned = reqs.len();
    let mut rcts_ms = Vec::with_capacity(planned);
    let mut small = Vec::new();
    let mut med = Vec::new();
    let mut large = Vec::new();
    let mut within_1s = 0;
    let mut within_5s = 0;
    for r in reqs {
        let rct_ms = match r.completed.filter(|&c| c <= cutoff) {
            Some(c) => {
                let rct = c.saturating_sub(r.scheduled);
                if rct <= secs(1) {
                    within_1s += 1;
                }
                if rct <= secs(5) {
                    within_5s += 1;
                }
                rct.as_secs_f64() * 1e3
            }
            None => cutoff.saturating_sub(r.scheduled).as_secs_f64() * 1e3,
        };
        rcts_ms.push(rct_ms);
        if r.size < 100 * 1024 {
            small.push(rct_ms);
        } else if r.size < 1024 * 1024 {
            med.push(rct_ms);
        } else {
            large.push(rct_ms);
        }
    }
    let completed = reqs
        .iter()
        .filter(|r| r.completed.is_some_and(|c| c <= cutoff))
        .count();
    let pct = |v: &mut Vec<f64>, q: f64| -> f64 {
        if v.is_empty() {
            return 0.0;
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let idx = ((v.len() as f64 * q).ceil() as usize)
            .saturating_sub(1)
            .min(v.len() - 1);
        v[idx]
    };
    let mean_ms = rcts_ms.iter().sum::<f64>() / planned.max(1) as f64;
    let p50_ms = pct(&mut rcts_ms, 0.50);
    let p90_ms = pct(&mut rcts_ms, 0.90);
    let p95_ms = pct(&mut rcts_ms, 0.95);
    let small_p95_ms = pct(&mut small, 0.95);
    let med_p95_ms = pct(&mut med, 0.95);
    let large_p95_ms = pct(&mut large, 0.95);
    RctSummary {
        planned,
        completed,
        within_1s,
        within_5s,
        mean_ms,
        p50_ms,
        p90_ms,
        p95_ms,
        small_p95_ms,
        med_p95_ms,
        large_p95_ms,
    }
}

#[test]
#[ignore]
fn academic_rct_benchmark() {
    let mahimahi_dir = "/Users/qwe/Desktop/my/project/copa-delta-repro/traces/mahimahi";
    let leo_dir = "/Users/qwe/Desktop/my/project/copa-delta-repro/traces/leocc/extracted";
    let scratch_traces =
        "/Users/qwe/.gemini/antigravity/brain/c5a8237b-bc0c-474b-8330-542f174e48e2/scratch/traces";
    let app_wk_path = "/Users/qwe/.gemini/antigravity/brain/c5a8237b-bc0c-474b-8330-542f174e48e2/scratch/workloads/app.wk";

    let cutoff = secs(260);
    let traces: Vec<(&str, Link)> = vec![
        (
            "ATT-LTE-2016",
            load_mahimahi_pkt_trace(
                &format!("{mahimahi_dir}/ATT-LTE-driving-2016.down"),
                ms(20),
                2_000_000,
                260,
            ),
        ),
        (
            "ATT-LTE-driving",
            load_mahimahi_pkt_trace(
                &format!("{mahimahi_dir}/ATT-LTE-driving.down"),
                ms(20),
                2_000_000,
                260,
            ),
        ),
        (
            "TMobile-LTE",
            load_mahimahi_pkt_trace(
                &format!("{mahimahi_dir}/TMobile-LTE-driving.down"),
                ms(20),
                2_000_000,
                260,
            ),
        ),
        (
            "Verizon-LTE",
            load_mahimahi_pkt_trace(
                &format!("{mahimahi_dir}/Verizon-LTE-driving.down"),
                ms(20),
                2_000_000,
                260,
            ),
        ),
        (
            "NYC-4G-Walk",
            load_mahimahi_pkt_trace(
                &format!("{scratch_traces}/nyc-walk-timessquare.trace"),
                ms(20),
                2_000_000,
                260,
            ),
        ),
        (
            "NYC-4G-Bus",
            load_mahimahi_pkt_trace(
                &format!("{scratch_traces}/nyc-drive-bus.trace"),
                ms(20),
                2_000_000,
                260,
            ),
        ),
        (
            "NYC-4G-Subway",
            load_mahimahi_pkt_trace(
                &format!("{scratch_traces}/nyc-subway.down"),
                ms(20),
                2_000_000,
                260,
            ),
        ),
        (
            "Lumos5G-Walk",
            load_lumos5g_trace(
                &format!("{scratch_traces}/5g_trace_100_walking.mbps"),
                ms(20),
                16_000_000,
                260,
            ),
        ),
        (
            "Starlink-Leo85",
            load_leocc_trace(
                &format!("{leo_dir}/Anonymous_A_downlink/85/bw_85.txt"),
                &format!("{leo_dir}/Anonymous_A_downlink/85/delay_85.txt"),
                16_000_000,
                260,
            ),
        ),
    ];

    let workloads: Vec<(&str, Vec<(Duration, u64)>)> = vec![
        ("Mortise-app.wk", load_mortise_app_wk(app_wk_path)),
        ("DCTCP-WebSearch", dctcp_web_search_workload()),
        ("VL2-DataMining", vl2_datamining_workload()),
        ("HTTP3-PageLoad", web_pageload_workload()),
    ];

    let ccs = [
        "copa-auto-v3",
        "copa-auto-v3-t98",
        "copa-auto-v3-nc",
        "copa-auto-v3a",
        "copa-auto-v3b",
        "copa-0.5",
        "bbr",
        "cubic",
    ];

    println!(
        "{:<16} {:<15} {:<14} {:>7} {:>6} {:>6} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}",
        "Trace",
        "Workload",
        "CC",
        "Done",
        "<=1s%",
        "<=5s%",
        "Mean(ms)",
        "P50(ms)",
        "P90(ms)",
        "P95(ms)",
        "<100K_95",
        "100K-1M",
        ">=1M_95"
    );

    for (wk_name, wk) in &workloads {
        for (tr_name, link) in &traces {
            for &cc_name in &ccs {
                let dummy = Source::copa(CopaConfig::default());
                let mut sim = Sim::new(link.clone(), vec![workload_flow(dummy, wk.clone())]);
                let epoch = sim.epoch();
                match cc_name {
                    "copa-auto-v3" => sim.set_copa_v3(0, copa_auto_v3(epoch, true)),
                    "copa-auto-v3-t98" => {
                        let mut cfg = copa_auto_v3(epoch, true);
                        cfg.tradeoff(0.98);
                        sim.set_copa_v3(0, cfg);
                    }
                    "copa-auto-v3-nc" => sim.set_copa_v3(0, copa_auto_v3(epoch, false)),
                    "copa-auto-v3a" => {
                        let mut cfg = copa_auto_v3(epoch, true);
                        cfg.variant(CopaAutoV3Variant::ProbeBw);
                        sim.set_copa_v3(0, cfg);
                    }
                    "copa-auto-v3b" => {
                        let mut cfg = copa_auto_v3(epoch, true);
                        cfg.variant(CopaAutoV3Variant::Diffusion);
                        sim.set_copa_v3(0, cfg);
                    }
                    "copa-0.5" => sim.set_copa(0, CopaConfig::default()),
                    "bbr" => {
                        sim.flows[0].source = Source::other(BbrConfig::default());
                    }
                    "cubic" => {
                        sim.flows[0].source = Source::other(CubicConfig::default());
                    }
                    _ => unreachable!(),
                }
                let rep = sim.run(cutoff, Duration::ZERO);
                let s = summarize_rct(&rep.requests[0], cutoff);
                println!(
                    "{:<16} {:<15} {:<14} {:>3}/{:<3} {:>5.1}% {:>5.1}% {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1}",
                    tr_name,
                    wk_name,
                    cc_name,
                    s.completed,
                    s.planned,
                    100.0 * s.within_1s as f64 / s.planned as f64,
                    100.0 * s.within_5s as f64 / s.planned as f64,
                    s.mean_ms,
                    s.p50_ms,
                    s.p90_ms,
                    s.p95_ms,
                    s.small_p95_ms,
                    s.med_p95_ms,
                    s.large_p95_ms,
                );
            }
        }
    }
}
