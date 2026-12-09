//! Fixed-point 64-bit integer math for `copa-auto-v5` (zero floating-point in the control core).
//!
//! Ported from `copa_auto_math.h` in `copa-delta-repro`.

/// Exact integer square root `floor(sqrt(x))` for `u64`.
#[inline]
pub(super) fn int_sqrt64(mut x: u64) -> u64 {
    let mut r = 0u64;
    let mut bit = 1u64 << 62;
    while bit > x {
        bit >>= 2;
    }
    while bit != 0 {
        if x >= r + bit {
            x -= r + bit;
            r = (r >> 1) + bit;
        } else {
            r >>= 1;
        }
        bit >>= 2;
    }
    r
}

/// Exact integer square root `floor(sqrt(x))` for `u128`.
#[inline]
pub(super) fn int_sqrt128(mut x: u128) -> u64 {
    let mut r = 0u128;
    let mut bit = 1u128 << 126;
    while bit > x {
        bit >>= 2;
    }
    while bit != 0 {
        if x >= r + bit {
            x -= r + bit;
            r = (r >> 1) + bit;
        } else {
            r >>= 1;
        }
        bit >>= 2;
    }
    r as u64
}

/// Closed-form queueing target `d_{q,theta}*` [us] maximizing `theta * ln(rho) - (1 - theta) * ln(D)`.
///
/// `theta_milli` is in `[10, 995]` (`500` = `0.50` power-optimal).
/// For `theta = 0.5`: `d_q* = j + sqrt(k * R0')`.
/// For general `theta`:
/// `a = 1 - 2 * theta`,
/// `d_q* = j + 2 * theta * R0' / (a + sqrt(a^2 + 4 * theta * (1 - theta) * R0' / k))`.
pub(super) fn copa_target_dq_us(
    jitter_us: u64,
    mut k_us: u64,
    mut base_rtt_us: u64,
    theta_milli: u32,
) -> u64 {
    if k_us == 0 {
        k_us = 1;
    }
    if base_rtt_us == 0 {
        base_rtt_us = 1000;
    }

    if theta_milli == 500 {
        let q_us = int_sqrt128(u128::from(k_us) * u128::from(base_rtt_us));
        return jitter_us.saturating_add(q_us);
    }

    let a_milli = 1000i64 - 2 * i64::from(theta_milli);
    let w4 = 4u128 * u128::from(theta_milli) * u128::from(1000 - theta_milli);
    let a2_1e12 = u128::from((a_milli * a_milli) as u64) * 1_000_000u128;
    let mut ratio_q = (u128::from(base_rtt_us) * 1_000_000u128) / u128::from(k_us);
    if ratio_q > 1_000_000_000_000u128 {
        ratio_q = 1_000_000_000_000u128;
    }
    let term_1e12 = w4 * ratio_q;
    let root_1e6 = int_sqrt128(a2_1e12 + term_1e12);
    let denom_1e6 = (a_milli * 1000 + root_1e6 as i64).max(1) as u128;
    let q_us = ((2u128 * u128::from(theta_milli) * u128::from(base_rtt_us) * 1000u128) / denom_1e6)
        as u64;
    jitter_us.saturating_add(q_us)
}
