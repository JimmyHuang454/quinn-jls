//! Fixed-point 64-bit integer math for `copa-auto-v3` (zero floating-point in the control core).
//!
//! Ported from `copa_auto_math.h` in `copa-delta-repro`.

/// Q16 fixed-point scale: 1.0 == 65536
pub(super) const COPA_Q16_SHIFT: u32 = 16;
/// 1.0 in Q16 fixed point
pub(super) const COPA_Q16_ONE: i64 = 1 << COPA_Q16_SHIFT;
/// ln(2) in Q16: 0.69314718056 * 65536 = 45426
pub(super) const COPA_LN2_Q16: i64 = 45426;
/// 1 / ln(2) in Q16: 1.44269504089 * 65536 = 94548
pub(super) const COPA_INV_LN2_Q16: i64 = 94548;

/// Delta is stored in Q20 fixed point: delta = 1.0 == (1 << 20) = 1_048_576.
pub(super) const COPA_DELTA_SHIFT: u32 = 20;
/// 1.0 in Q20 fixed point
pub(super) const COPA_DELTA_ONE: u64 = 1 << COPA_DELTA_SHIFT;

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

#[inline]
fn fls64(x: u64) -> i32 {
    if x == 0 {
        0
    } else {
        64 - x.leading_zeros() as i32
    }
}

/// Natural logarithm `ln(num / den)` in Q16 fixed point, for `num > 0`, `den > 0`.
///
/// Uses binary normalization `x = 2^e * m` (`m in [1, 2)`) and a 4-term `atanh` series
/// `ln(m) = 2 * (z + z^3/3 + z^5/5 + z^7/7)` where `z = (m - 1)/(m + 1)` in `[0, 1/3)`.
pub(super) fn copa_ln_ratio_q16(mut num: u64, mut den: u64) -> i64 {
    if num == 0 {
        num = 1;
    }
    if den == 0 {
        den = 1;
    }

    let e_num = fls64(num) - 1;
    let e_den = fls64(den) - 1;

    let m_num = if e_num >= 20 {
        num >> (e_num - 20)
    } else {
        num << (20 - e_num)
    };
    let m_den = if e_den >= 20 {
        den >> (e_den - 20)
    } else {
        den << (20 - e_den)
    };

    let mut exp2 = e_num - e_den;
    let mut m = (m_num << 20) / m_den;
    if m < (1u64 << 20) {
        m <<= 1;
        exp2 -= 1;
    }

    let z = (((m - (1u64 << 20)) << 20) / (m + (1u64 << 20))) as i64;
    let z2 = (z * z) >> 20;

    let mut sum = z;
    let mut term = (z * z2) >> 20;
    sum += term / 3;
    term = (term * z2) >> 20;
    sum += term / 5;
    term = (term * z2) >> 20;
    sum += term / 7;

    let ln_m = (sum * 2) >> 4;
    i64::from(exp2) * COPA_LN2_Q16 + ln_m
}

/// Exponential `exp(x_q16)` returned in Q16 (`exp(x) * 65536`).
///
/// Clamps `x_q16` to `[-12 * 65536, +12 * 65536]` to prevent overflow.
/// Uses range reduction `x = k * ln(2) + r`, `|r| <= ln(2) / 2`, and 6th-order Taylor.
pub(super) fn copa_exp_q16(x_q16: i64) -> u64 {
    let x_q16 = x_q16.clamp(-12 * COPA_Q16_ONE, 12 * COPA_Q16_ONE);
    let k = if x_q16 >= 0 {
        (x_q16 * COPA_INV_LN2_Q16 + (1i64 << 31)) >> 32
    } else {
        -(((-x_q16) * COPA_INV_LN2_Q16 + (1i64 << 31)) >> 32)
    };

    let r = (x_q16 - k * COPA_LN2_Q16) * 256; // Q24
    let mut sum = 1i64 << 24;
    let mut term = r;
    sum += term;
    term = (term * r) >> 24;
    sum += term / 2;
    term = (term * r) >> 24;
    sum += term / 6;
    term = (term * r) >> 24;
    sum += term / 24;
    term = (term * r) >> 24;
    sum += term / 120;
    term = (term * r) >> 24;
    sum += term / 720;

    if sum < 1 {
        sum = 1;
    }
    let mut res = (sum as u64) >> 8;
    if k >= 0 {
        let shift = k.min(30) as u32;
        res <<= shift;
    } else {
        let shift = -k;
        if shift > 30 {
            return 1;
        }
        res >>= shift as u32;
    }
    res.max(1)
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
        return jitter_us + q_us;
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
    jitter_us + q_us
}
