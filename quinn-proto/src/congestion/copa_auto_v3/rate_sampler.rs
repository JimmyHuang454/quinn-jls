//! RFC `draft-cheng-iccrg-delivery-rate-estimation` delivery-rate sampler for QUIC `SpaceId::Data`.

use std::collections::BTreeMap;

use crate::Instant;

const MAX_TRACKED_PACKETS: usize = 8192;
const PRUNE_LAG_PACKETS: u64 = 4096;

#[derive(Debug, Clone, Copy)]
struct PacketRateState {
    sent_time: Instant,
    size: u64,
    delivered: u64,
    delivered_time: Instant,
    first_sent_time: Instant,
    is_app_limited: bool,
}

/// Delivery-rate measurement produced at the end of an ACK batch
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct RateSample {
    /// Estimated delivery rate in bytes per second (`0` if unavailable)
    pub(super) rate_bps: u64,
    /// Whether the sample was taken while application-limited
    pub(super) is_app_limited: bool,
}

/// Tracks sent and acknowledged `SpaceId::Data` packets to produce per-ACK delivery rate samples
#[derive(Debug, Clone, Default)]
pub(super) struct RateSampler {
    delivered: u64,
    delivered_time: Option<Instant>,
    first_sent_time: Option<Instant>,
    app_limited_until: Option<u64>,
    in_flight: u64,
    sent: BTreeMap<u64, PacketRateState>,
    batch_ref: Option<PacketRateState>,
}

impl RateSampler {
    pub(super) fn on_packet_sent(&mut self, now: Instant, pn: u64, bytes: u64) {
        if self.in_flight == 0 || self.delivered_time.is_none() {
            self.first_sent_time = Some(now);
            self.delivered_time = Some(now);
        }
        let state = PacketRateState {
            sent_time: now,
            size: bytes,
            delivered: self.delivered,
            delivered_time: self.delivered_time.unwrap_or(now),
            first_sent_time: self.first_sent_time.unwrap_or(now),
            is_app_limited: self.app_limited_until.is_some(),
        };
        if let Some(prev) = self.sent.insert(pn, state) {
            self.in_flight = self.in_flight.saturating_sub(prev.size);
        }
        self.in_flight = self.in_flight.saturating_add(bytes);
        while self.sent.len() > MAX_TRACKED_PACKETS {
            if let Some((&oldest_pn, _)) = self.sent.first_key_value() {
                if let Some(removed) = self.sent.remove(&oldest_pn) {
                    self.in_flight = self.in_flight.saturating_sub(removed.size);
                }
            } else {
                break;
            }
        }
    }

    pub(super) fn on_app_limited(&mut self, in_flight: u64) {
        self.app_limited_until = Some(self.delivered.saturating_add(in_flight).max(1));
    }

    pub(super) fn on_packet_acked(&mut self, now: Instant, pn: u64, bytes: u64) {
        self.delivered = self.delivered.saturating_add(bytes);
        self.delivered_time = Some(now);

        if let Some(pkt) = self.sent.remove(&pn) {
            self.in_flight = self.in_flight.saturating_sub(pkt.size);
            self.first_sent_time = Some(pkt.sent_time);
            let replace = match self.batch_ref {
                None => true,
                Some(prev) => {
                    pkt.delivered > prev.delivered
                        || (pkt.delivered == prev.delivered && pkt.sent_time >= prev.sent_time)
                }
            };
            if replace {
                self.batch_ref = Some(pkt);
            }
        }

        if self
            .app_limited_until
            .is_some_and(|threshold| self.delivered > threshold)
        {
            self.app_limited_until = None;
        }
    }

    pub(super) fn on_packet_lost(&mut self, pn: u64) {
        if let Some(pkt) = self.sent.remove(&pn) {
            self.in_flight = self.in_flight.saturating_sub(pkt.size);
        }
    }

    pub(super) fn on_packet_discarded(&mut self, pn: u64) {
        self.on_packet_lost(pn);
    }

    pub(super) fn finish_ack_batch(
        &mut self,
        now: Instant,
        conn_app_limited: bool,
        largest_acked: Option<u64>,
    ) -> RateSample {
        if let Some(largest) = largest_acked.and_then(|p| p.checked_sub(PRUNE_LAG_PACKETS)) {
            while let Some((&oldest_pn, _)) = self.sent.first_key_value() {
                if oldest_pn < largest {
                    if let Some(removed) = self.sent.remove(&oldest_pn) {
                        self.in_flight = self.in_flight.saturating_sub(removed.size);
                    }
                } else {
                    break;
                }
            }
        }

        let Some(ref_pkt) = self.batch_ref.take() else {
            return RateSample {
                rate_bps: 0,
                is_app_limited: conn_app_limited,
            };
        };

        let delivered_delta = self.delivered.saturating_sub(ref_pkt.delivered);
        let send_elapsed = ref_pkt
            .sent_time
            .saturating_duration_since(ref_pkt.first_sent_time);
        let ack_elapsed = now.saturating_duration_since(ref_pkt.delivered_time);
        let interval = send_elapsed.max(ack_elapsed);
        let rate_bps = if delivered_delta > 0 && !interval.is_zero() {
            let nanos = interval.as_nanos();
            ((u128::from(delivered_delta) * 1_000_000_000u128) / nanos) as u64
        } else {
            0
        };

        RateSample {
            rate_bps,
            is_app_limited: conn_app_limited || ref_pkt.is_app_limited,
        }
    }
}
