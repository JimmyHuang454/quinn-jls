#[cfg(feature = "qlog")]
use std::{fs::File, io::BufWriter, path::PathBuf};
use std::{io, net::SocketAddr, num::ParseIntError, str::FromStr, sync::Arc, time::Duration};

use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};
#[cfg(feature = "qlog")]
use quinn::QlogConfig;
use quinn::{
    congestion::{self, ControllerFactory},
    udp::UdpSocketState,
    AckFrequencyConfig, TransportConfig, VarInt,
};
use rustls::crypto::ring::cipher_suite;
use socket2::{Domain, Protocol, Socket, Type};
use tracing::warn;

#[cfg_attr(not(feature = "json-output"), allow(dead_code))]
pub mod stats;

pub mod noprotection;

pub mod client;
pub mod server;

// Common options between client and server binary
#[derive(Parser)]
pub struct CommonOpt {
    /// Send buffer size in bytes
    ///
    /// This can use SI suffixes for sizes. For example, 1M will request
    /// 1MiB, 10G will request 10GiB.
    #[clap(long, default_value = "2M", value_parser = parse_byte_size)]
    pub send_buffer_size: u64,
    /// Receive buffer size in bytes
    ///
    /// This can use SI suffixes for sizes. For example, 1M will request
    /// 1MiB, 10G will request 10GiB.
    #[clap(long, default_value = "2M", value_parser = parse_byte_size)]
    pub recv_buffer_size: u64,
    /// Whether to print connection statistics
    #[clap(long)]
    pub conn_stats: bool,
    /// Perform NSS-compatible TLS key logging to the file specified in `SSLKEYLOGFILE`.
    #[clap(long = "keylog")]
    pub keylog: bool,
    /// UDP payload size that the network must be capable of carrying
    #[clap(long, default_value = "1200")]
    pub initial_mtu: u16,
    /// Disable packet encryption/decryption (for debugging purpose)
    #[clap(long = "no-protection")]
    pub no_protection: bool,
    /// The initial round-trip-time (in msecs)
    #[clap(long, group = "common")]
    pub initial_rtt: Option<u64>,
    /// Ack Frequency mode
    #[clap(long = "ack-frequency")]
    pub ack_frequency: bool,
    /// Congestion algorithm to use
    #[clap(long = "congestion")]
    pub cong_alg: Option<CongestionAlgorithm>,
    /// Fixed jitter floor for copa-auto (v3/v4/v5) in ms (< 0 probes online, 0 fixes j=0, > 0 fixes j)
    #[clap(
        long = "copa-jitter-ms",
        default_value_t = -1.0,
        allow_hyphen_values = true
    )]
    pub copa_jitter_ms: f64,
    /// Preference theta of copa-auto (v3/v4/v5) between throughput and delay, within [0.01, 0.995]: 0.5
    /// maximizes power, lower values favor delay, higher values favor throughput
    #[clap(long = "copa-tradeoff", default_value_t = 0.5)]
    pub copa_tradeoff: f64,
    /// Maximum number of bytes the peer may transmit without acknowledgement on any one stream
    /// before becoming blocked.
    ///
    /// This can use SI suffixes for sizes. For example, 1M will limit to
    /// 1MiB, 10G will limit to 10GiB.
    #[clap(long, value_parser = parse_byte_size)]
    pub stream_receive_window: Option<u64>,
    /// Maximum number of bytes the peer may transmit across all streams of a connection before
    /// becoming blocked.
    ///
    /// This can use SI suffixes for sizes. For example, 1M will limit to
    /// 1MiB, 10G will limit to 10GiB.
    #[clap(long, value_parser = parse_byte_size)]
    pub receive_window: Option<u64>,
    /// Maximum number of bytes to transmit to a peer without acknowledgment
    ///
    /// This can use SI suffixes for sizes. For example, 1M will limit to
    /// 1MiB, 10G will limit to 10GiB.
    #[clap(long, value_parser = parse_byte_size)]
    pub send_window: Option<u64>,
    /// Max UDP payload size in bytes
    #[clap(long, default_value = "1472")]
    pub max_udp_payload_size: u16,
    /// Implement fair queuing for outgoing streams with the same priority
    #[clap(long = "send-fairness", default_value_t = true, action = clap::ArgAction::Set)]
    pub send_fairness: bool,
    /// qlog output file
    #[cfg(feature = "qlog")]
    #[clap(long = "qlog")]
    pub qlog_file: Option<PathBuf>,
}

impl CommonOpt {
    pub fn build_transport_config(
        &self,
        #[cfg(feature = "qlog")] name: &str,
    ) -> io::Result<TransportConfig> {
        let mut transport = TransportConfig::default();
        transport.initial_mtu(self.initial_mtu);
        transport.send_fairness(self.send_fairness);

        if let Some(initial_rtt) = self.initial_rtt {
            transport.initial_rtt(Duration::from_millis(initial_rtt));
        }

        if self.ack_frequency {
            transport.ack_frequency_config(Some(AckFrequencyConfig::default()));
        }

        if let Some(cong_alg) = self.cong_alg {
            transport.congestion_controller_factory(
                cong_alg.build_with_copa_options(self.copa_jitter_ms, self.copa_tradeoff),
            );
        }

        if let Some(stream_receive_window) = self.stream_receive_window {
            transport.stream_receive_window(
                VarInt::from_u64(stream_receive_window).unwrap_or(VarInt::MAX),
            );
        }

        if let Some(receive_window) = self.receive_window {
            transport.receive_window(VarInt::from_u64(receive_window).unwrap_or(VarInt::MAX));
        }

        if let Some(send_window) = self.send_window {
            transport.send_window(send_window);
        }

        #[cfg(feature = "qlog")]
        if let Some(qlog_file) = &self.qlog_file {
            let mut qlog = QlogConfig::default();
            let file = File::create(qlog_file)?;
            let writer = BufWriter::new(file);
            qlog.writer(Box::new(writer)).title(Some(name.into()));
            transport.qlog_stream(qlog.into_stream());
        }

        Ok(transport)
    }

    pub fn bind_socket(&self, addr: SocketAddr) -> Result<std::net::UdpSocket> {
        let socket = Socket::new(Domain::for_address(addr), Type::DGRAM, Some(Protocol::UDP))
            .context("create socket")?;

        if addr.is_ipv6() {
            socket.set_only_v6(false).context("set_only_v6")?;
        }

        socket
            .bind(&socket2::SockAddr::from(addr))
            .context("binding endpoint")?;

        let socket_state = UdpSocketState::new((&socket).into())?;
        socket_state
            .set_send_buffer_size((&socket).into(), self.send_buffer_size as usize)
            .context("send buffer size")?;
        socket_state
            .set_recv_buffer_size((&socket).into(), self.recv_buffer_size as usize)
            .context("recv buffer size")?;

        let buf_size = socket_state
            .send_buffer_size((&socket).into())
            .context("send buffer size")?;
        if buf_size < self.send_buffer_size as usize {
            warn!(
                "Unable to set desired send buffer size. Desired: {}, Actual: {}",
                self.send_buffer_size, buf_size
            );
        }

        let buf_size = socket_state
            .recv_buffer_size((&socket).into())
            .context("recv buffer size")?;
        if buf_size < self.recv_buffer_size as usize {
            warn!(
                "Unable to set desired recv buffer size. Desired: {}, Actual: {}",
                self.recv_buffer_size, buf_size
            );
        }

        Ok(socket.into())
    }
}

pub fn parse_byte_size(s: &str) -> Result<u64, ParseIntError> {
    let s = s.trim();

    let multiplier = match s.chars().last() {
        Some('T') => 1024 * 1024 * 1024 * 1024,
        Some('G') => 1024 * 1024 * 1024,
        Some('M') => 1024 * 1024,
        Some('k') => 1024,
        _ => 1,
    };

    let s = match multiplier {
        1 => s,
        _ => &s[..s.len() - 1],
    };

    Ok(u64::from_str(s)? * multiplier)
}

#[derive(Clone, Copy, ValueEnum)]
pub enum CongestionAlgorithm {
    Cubic,
    /// BBRv1, the default BBR (also accepted as `bbr`)
    #[value(alias = "bbr")]
    Bbr1,
    /// BBRv2 (ported from quiche)
    Bbr2,
    /// BBRv3
    Bbr3,
    NewReno,
    /// Copa, delta 0.5, competitive mode on
    Copa,
    /// Copa with the competitive mode off
    CopaNc,
    /// Copa-Auto v3 (Hybrid), competitive mode on
    CopaAutoV3,
    /// Copa-Auto v3 (Hybrid), competitive mode off
    CopaAutoV3Nc,
    /// Copa-Auto v3a (Scheme A unbiased-mean ProbeBW), competitive mode on
    CopaAutoV3a,
    /// Copa-Auto v3a (Scheme A unbiased-mean ProbeBW), competitive mode off
    CopaAutoV3aNc,
    /// Copa-Auto v3b (Scheme B passive multi-scale Queue-Diffusion), competitive mode on
    CopaAutoV3b,
    /// Copa-Auto v3b (Scheme B passive multi-scale Queue-Diffusion), competitive mode off
    CopaAutoV3bNc,
    /// Copa-Auto v4, competitive mode on
    CopaAutoV4,
    /// Copa-Auto v4, competitive mode off
    CopaAutoV4Nc,
    /// Copa-Auto v5, competitive mode on
    CopaAutoV5,
    /// Copa-Auto v5, competitive mode off
    CopaAutoV5Nc,
}

impl CongestionAlgorithm {
    pub fn build(self) -> Arc<dyn ControllerFactory + Send + Sync + 'static> {
        self.build_with_copa_options(-1.0, 0.5)
    }

    /// Build a controller factory with `copa-auto` jitter floor and throughput/delay tradeoff
    pub fn build_with_copa_options(
        self,
        copa_jitter_ms: f64,
        copa_tradeoff: f64,
    ) -> Arc<dyn ControllerFactory + Send + Sync + 'static> {
        let v3 = |mut cfg: congestion::CopaAutoV3Config| {
            cfg.jitter_floor_ms(copa_jitter_ms).tradeoff(copa_tradeoff);
            Arc::new(cfg) as Arc<dyn ControllerFactory + Send + Sync + 'static>
        };
        let v4 = |mut cfg: congestion::CopaAutoV4Config| {
            cfg.jitter_floor_ms(copa_jitter_ms).tradeoff(copa_tradeoff);
            Arc::new(cfg) as Arc<dyn ControllerFactory + Send + Sync + 'static>
        };
        let v5 = |mut cfg: congestion::CopaAutoV5Config| {
            cfg.jitter_floor_ms(copa_jitter_ms).tradeoff(copa_tradeoff);
            Arc::new(cfg) as Arc<dyn ControllerFactory + Send + Sync + 'static>
        };
        match self {
            Self::Cubic => Arc::new(congestion::CubicConfig::default()),
            Self::Bbr1 => Arc::new(congestion::Bbr1Config::default()),
            Self::Bbr2 => Arc::new(congestion::Bbr2Config::default()),
            Self::Bbr3 => Arc::new(congestion::Bbr3Config::default()),
            Self::NewReno => Arc::new(congestion::NewRenoConfig::default()),
            Self::Copa => Arc::new(congestion::CopaConfig::default()),
            Self::CopaNc => Arc::new(congestion::CopaConfig::copa_nc()),
            Self::CopaAutoV3 => v3(congestion::CopaAutoV3Config::default()),
            Self::CopaAutoV3Nc => v3(congestion::CopaAutoV3Config::copa_auto_v3_nc()),
            Self::CopaAutoV3a => v3(congestion::CopaAutoV3Config::copa_auto_v3a()),
            Self::CopaAutoV3aNc => v3(congestion::CopaAutoV3Config::copa_auto_v3a_nc()),
            Self::CopaAutoV3b => v3(congestion::CopaAutoV3Config::copa_auto_v3b()),
            Self::CopaAutoV3bNc => v3(congestion::CopaAutoV3Config::copa_auto_v3b_nc()),
            Self::CopaAutoV4 => v4(congestion::CopaAutoV4Config::default()),
            Self::CopaAutoV4Nc => v4(congestion::CopaAutoV4Config::copa_auto_v4_nc()),
            Self::CopaAutoV5 => v5(congestion::CopaAutoV5Config::default()),
            Self::CopaAutoV5Nc => v5(congestion::CopaAutoV5Config::copa_auto_v5_nc()),
        }
    }
}

pub static PERF_CIPHER_SUITES: &[rustls::SupportedCipherSuite] = &[
    cipher_suite::TLS13_AES_128_GCM_SHA256,
    cipher_suite::TLS13_AES_256_GCM_SHA384,
    cipher_suite::TLS13_CHACHA20_POLY1305_SHA256,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_copa_auto_v3_options() {
        let opt = CommonOpt::try_parse_from([
            "perf",
            "--congestion",
            "copa-auto-v3",
            "--copa-jitter-ms",
            "-1",
        ])
        .unwrap();
        assert_eq!(opt.copa_jitter_ms, -1.0);
        assert!(opt.send_fairness);

        let opt = CommonOpt::try_parse_from([
            "perf",
            "--congestion",
            "copa-auto-v3-nc",
            "--copa-jitter-ms",
            "10",
            "--copa-tradeoff",
            "0.98",
            "--send-fairness",
            "false",
        ])
        .unwrap();
        assert_eq!(opt.copa_jitter_ms, 10.0);
        assert_eq!(opt.copa_tradeoff, 0.98);
        assert!(!opt.send_fairness);
        opt.build_transport_config(
            #[cfg(feature = "qlog")]
            "test",
        )
        .unwrap();

        for alg in [
            "copa-auto-v3a",
            "copa-auto-v3a-nc",
            "copa-auto-v3b",
            "copa-auto-v3b-nc",
            "copa-auto-v4",
            "copa-auto-v4-nc",
            "copa-auto-v5",
            "copa-auto-v5-nc",
        ] {
            let opt = CommonOpt::try_parse_from(["perf", "--congestion", alg]).unwrap();
            opt.build_transport_config(
                #[cfg(feature = "qlog")]
                "test",
            )
            .unwrap();
        }
    }
}
