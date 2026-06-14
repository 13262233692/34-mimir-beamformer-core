mod aligned_alloc;
mod vita49;
mod io_uring_plane;
mod geometry;
mod beamformer;
mod spectrum;

use std::io::Write;
use std::time::Instant;

use clap::Parser;
use log::{error, info, warn};
use num_complex::Complex64;

use aligned_alloc::{ALIGN_AVX512, F64Buffer, IqBuffer, assert_aligned};
use beamformer::{
    BeamformerConfig, BeamformerKernel, BeamformingWeights, DigitalDelayLine,
    HomogeneousMatrixCore, SIMD_ALIGN, SpectrumEstimator,
};
use geometry::{
    AntennaArray, AntennaElement, DelayEngine, EquatorialCoords, ItrfPosition, Lst,
};
use spectrum::{
    FourierEngine, FkTransformer, PowerSpectrumEstimator, RfiMitigation, TerminalSpectrumDisplay,
};
use vita49::{Vita49BatchParser, Vita49Packet};

#[derive(Parser, Debug)]
#[clap(
    name = "mimir-beamformer-core",
    version = "0.1.0",
    about = "Mimir: High-performance radio telescope array digital beamformer"
)]
struct Cli {
    #[clap(short, long, default_value = "/dev/null")]
    device: String,

    #[clap(short, long, default_value_t = 64)]
    ring_depth: u32,

    #[clap(short = 'b', long, default_value_t = 1048576)]
    block_size: usize,

    #[clap(short = 'R', long, default_value_t = 1)]
    ring_count: usize,

    #[clap(long, default_value_t = 8)]
    n_antennas: usize,

    #[clap(long, default_value_t = 64)]
    n_channels: usize,

    #[clap(long, default_value_t = 65536)]
    n_time_samples: usize,

    #[clap(long, default_value_t = 1e9)]
    sample_rate: f64,

    #[clap(long, default_value_t = 1.4e9)]
    center_freq: f64,

    #[clap(long, default_value_t = 400e6)]
    bandwidth: f64,

    #[clap(long, default_value_t = 5.5)]
    source_ra: f64,

    #[clap(long, default_value_t = 41.3)]
    source_dec: f64,

    #[clap(long, default_value_t = 100.0)]
    array_radius: f64,

    #[clap(long, default_value_t = 30.0)]
    array_lat: f64,

    #[clap(long, default_value_t = 120.0)]
    array_lon: f64,

    #[clap(long, default_value_t = 7)]
    rfi_median_window: usize,

    #[clap(long, default_value_t = 3.5)]
    rfi_sigma: f64,

    #[clap(long, default_value_t = 80)]
    histogram_bars: usize,

    #[clap(long, default_value_t = 20)]
    histogram_height: usize,

    #[clap(long)]
    simulate: bool,

    #[clap(long)]
    benchmark: bool,
}

fn build_array(n_antennas: usize, radius: f64, lat: f64, lon: f64, alt: f64) -> AntennaArray {
    let ref_pos = ItrfPosition::from_geodetic(lat, lon, alt);
    let mut antennas = Vec::with_capacity(n_antennas);
    for i in 0..n_antennas {
        let angle = 2.0 * std::f64::consts::PI * (i as f64) / (n_antennas as f64);
        let dx = radius * angle.cos();
        let dy = radius * angle.sin();
        let pos = ItrfPosition::new(ref_pos.x + dx, ref_pos.y + dy, ref_pos.z);
        antennas.push(AntennaElement::new(i, pos, format!("ANT{:03}", i)));
    }
    AntennaArray::new(antennas, ref_pos)
}

fn generate_test_signal(
    n_antennas: usize,
    n_samples: usize,
    config: &BeamformerConfig,
    delays: &[geometry::GeometricDelay],
) -> Vec<IqBuffer<ALIGN_AVX512>> {
    let mut signals = Vec::with_capacity(n_antennas);
    for ant_idx in 0..n_antennas {
        let delay_secs = if ant_idx < delays.len() {
            delays[ant_idx].delay_secs
        } else {
            0.0
        };
        let mut samples = IqBuffer::<ALIGN_AVX512>::with_capacity(n_samples);
        for t in 0..n_samples {
            let time = t as f64 / config.sample_rate_hz;
            let phase = 2.0 * std::f64::consts::PI * config.center_frequency_hz * (time + delay_secs);
            let noise_re = ((t * 17 + ant_idx * 31) as f64 * 0.001).sin() * 0.01;
            let noise_im = ((t * 13 + ant_idx * 37) as f64 * 0.001).cos() * 0.01;
            samples.push(Complex64::new(phase.cos() + noise_re, phase.sin() + noise_im));
        }
        assert_aligned(samples.as_ptr(), ALIGN_AVX512);
        signals.push(samples);
    }
    signals
}

fn run_simulation(cli: &Cli) {
    let config = BeamformerConfig {
        n_antennas: cli.n_antennas,
        n_channels: cli.n_channels,
        n_time_samples: cli.n_time_samples,
        sample_rate_hz: cli.sample_rate,
        center_frequency_hz: cli.center_freq,
        bandwidth_hz: cli.bandwidth,
    };

    info!("=== Mimir Beamformer Core (SIMD Aligned Edition) ===");
    info!("SIMD alignment requirement: {} bytes (AVX-512)", SIMD_ALIGN);
    info!("Array: {} antennas, radius {:.1} m", cli.n_antennas, cli.array_radius);
    info!(
        "Source: RA {:.4}h, Dec {:.4}°",
        cli.source_ra, cli.source_dec
    );
    info!(
        "Signal: {:.3} Msps, center {:.3} GHz, bandwidth {:.3} MHz",
        cli.sample_rate / 1e6,
        cli.center_freq / 1e9,
        cli.bandwidth / 1e6
    );
    info!(
        "Processing: {} channels × {} time samples",
        cli.n_channels, cli.n_time_samples
    );

    let array = build_array(
        cli.n_antennas,
        cli.array_radius,
        cli.array_lat,
        cli.array_lon,
        100.0,
    );
    let source = EquatorialCoords::new(cli.source_ra, cli.source_dec);

    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    let lon_rad = cli.array_lon.to_radians();
    let lst = Lst::from_unix_epoch(now, lon_rad);

    info!("LST: {:.6} rad ({:.4} h)", lst.rad(), lst.rad().to_degrees() / 15.0);

    let delays = DelayEngine::compute_delays(
        &array,
        &source,
        lst,
        config.sample_rate_hz,
        config.center_frequency_hz,
    );

    info!("--- Geometric Delays ---");
    for d in &delays {
        info!(
            "  ANT{:03}: delay={:.6e} s, samples={}, phase={:.6} rad",
            d.antenna_id, d.delay_secs, d.delay_samples, d.phase_rad
        );
    }

    let raw_signals = generate_test_signal(cli.n_antennas, cli.n_time_samples, &config, &delays);
    info!(
        "Aligned signal buffers allocated: {} × {} samples (each aligned to {} bytes)",
        raw_signals.len(),
        raw_signals[0].len(),
        SIMD_ALIGN
    );
    for (i, s) in raw_signals.iter().enumerate() {
        let addr = s.as_ptr() as usize;
        assert_eq!(
            addr % SIMD_ALIGN, 0,
            "FATAL: ANT{} buffer alignment violation! addr={:#018x} mod {} = {}",
            i, addr, SIMD_ALIGN, addr % SIMD_ALIGN
        );
    }

    let start = Instant::now();

    let mut corrected_signals: Vec<IqBuffer<ALIGN_AVX512>> = Vec::with_capacity(cli.n_antennas);
    for (ant_idx, iq_stream) in raw_signals.iter().enumerate() {
        let mut data = iq_stream.clone();
        if ant_idx < delays.len() {
            let corrected =
                DigitalDelayLine::apply_coarse_delay(&data, -delays[ant_idx].delay_samples);
            data = corrected;

            let phases = {
                let coarse = delays[ant_idx].delay_samples;
                let frac_delay =
                    delays[ant_idx].delay_secs - (coarse as f64 / config.sample_rate_hz);
                let mut phases = F64Buffer::<ALIGN_AVX512>::with_capacity(config.n_channels);
                for ch in 0..config.n_channels {
                    let freq = config.channel_frequency(ch);
                    let phase = -2.0 * std::f64::consts::PI * freq * frac_delay;
                    phases.push(phase);
                }
                assert_aligned(phases.as_ptr(), ALIGN_AVX512);
                phases
            };
            DigitalDelayLine::apply_fine_phase_correction(
                &mut data,
                &phases,
                config.n_channels,
                config.n_time_samples,
            );
        }
        corrected_signals.push(data);
    }

    let weights = BeamformingWeights::from_delays(
        &delays
            .iter()
            .map(|d| {
                beamformer::DelayLineCoeffs::from_geometric_delay(d, &config, lst, &source)
            })
            .collect::<Vec<_>>(),
        &config,
    );
    let weight_addr = weights.weights.as_ptr() as usize;
    info!(
        "Beamforming weights: {} entries, base addr {:#018x} (mod {} = {})",
        weights.n_antennas, weight_addr, SIMD_ALIGN, weight_addr % SIMD_ALIGN
    );

    let beam_output = BeamformerKernel::beamform(&corrected_signals, &weights);
    let beam_addr = beam_output.as_ptr() as usize;
    info!(
        "Beam output: {} samples, base addr {:#018x} (mod {} = {})",
        beam_output.len(), beam_addr, SIMD_ALIGN, beam_addr % SIMD_ALIGN
    );

    let elapsed = start.elapsed();
    let total_samples = cli.n_antennas * cli.n_time_samples;
    let throughput_msps = total_samples as f64 / elapsed.as_secs_f64() / 1e6;

    info!("--- Beamforming Result ---");
    info!(
        "  Output samples: {}, elapsed: {:.3?}",
        beam_output.len(),
        elapsed
    );
    info!(
        "  Throughput: {:.2} MS/s ({} antennas × {} samples)",
        throughput_msps, cli.n_antennas, cli.n_time_samples
    );

    let power = BeamformerKernel::compute_output_power(&beam_output);
    info!("  Beam power (avg): {:.6e}", power);

    let spectrum = SpectrumEstimator::power_spectrum(&[beam_output.clone()]);
    info!("  Spectral channels: {}", spectrum.len());

    let freqs: Vec<f64> = (0..cli.n_channels)
        .map(|ch| config.channel_frequency(ch))
        .collect();
    let delay_matrix = HomogeneousMatrixCore::build_phase_rotation_matrix(&delays, &freqs);
    info!(
        "  Phase rotation matrix: {}×{} (freq × antenna)",
        delay_matrix.len(),
        delay_matrix.get(0).map(|r| r.len()).unwrap_or(0)
    );
    for (i, row) in delay_matrix.iter().enumerate().take(3) {
        let row_addr = row.as_ptr() as usize;
        info!(
            "    Row {}: {:#018x} (mod {} = {})",
            i, row_addr, SIMD_ALIGN, row_addr % SIMD_ALIGN
        );
    }

    info!("=== Spectrum Analysis Pipeline ===");
    let mut fourier = FourierEngine::new();

    {
        info!("  [1/5] 2D-FFT → f-k Domain ({} antennas × {} samples)", cli.n_antennas, cli.n_time_samples);
        let fk = FkTransformer::transform(
            &mut fourier,
            &corrected_signals,
            cli.n_channels,
            cli.n_time_samples,
        );
        info!(
            "    f-k matrix: {} × {} freq bins, wavenumber axis: {:.4}..{:.4}",
            fk.data.len(), fk.n_freq_bins,
            fk.wavenumber_axis.iter().cloned().fold(f64::INFINITY, f64::min),
            fk.wavenumber_axis.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        );
    }

    info!("  [2/5] Periodogram PSD on beam output (Welch, segment=2048, overlap=0.5)");
    let welch_psd = PowerSpectrumEstimator::welch_method(
        &mut fourier,
        &beam_output,
        2048.min(beam_output.len()),
        0.5,
    );
    info!(
        "    Raw PSD range: {:.3e} .. {:.3e}",
        welch_psd.iter().cloned().fold(f64::INFINITY, f64::min),
        welch_psd.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
    );

    info!(
        "  [3/5] RFI Mitigation: median window={}, σ-clip={}",
        cli.rfi_median_window, cli.rfi_sigma
    );
    let (clean_psd, raw_psd) = RfiMitigation::hybrid_rfi_clean(
        &mut fourier,
        &beam_output,
        cli.rfi_median_window,
        cli.rfi_sigma,
    );
    let mut rfi_masked = 0usize;
    for i in 0..clean_psd.len() {
        if (clean_psd[i] - raw_psd[i]).abs() > 1e-15 {
            rfi_masked += 1;
        }
    }
    info!("    Masked RFI bins: {} / {}", rfi_masked, clean_psd.len());

    info!("  [4/5] Cross-spectrum with first antenna for coherence check");
    if !corrected_signals.is_empty() {
        let csd = PowerSpectrumEstimator::cross_spectrum(
            &mut fourier,
            &corrected_signals[0],
            &beam_output,
        );
        info!("    Cross-spectrum bins: {}", csd.len());
    }

    info!("  [5/5] Render ASCII panoramic spectrum");
    let center_hz = cli.center_freq;
    let bw_hz = cli.bandwidth;
    let title = format!(
        "★ MIMIR BEAMFORMER ★  Sky Coords: RA={:.3}h Dec={:+.2}°  —  Full-Band Power Spectrum",
        cli.source_ra, cli.source_dec
    );
    let spectral_plot = TerminalSpectrumDisplay::render_spectral_line(
        &clean_psd,
        center_hz,
        bw_hz,
        &title,
    );
    {
        let stdout = std::io::stdout();
        let mut lock = stdout.lock();
        let _ = writeln!(lock, "\n{}", spectral_plot);

        let raw_plot = TerminalSpectrumDisplay::render_spectral_line(
            &raw_psd,
            center_hz,
            bw_hz,
            "Raw (Pre-RFI) Periodogram — comparison",
        );
        let _ = writeln!(lock, "{}", raw_plot);

        if !corrected_signals.is_empty() && corrected_signals.len() >= 2 {
            let ch0_psd = PowerSpectrumEstimator::periodogram(&mut fourier, &corrected_signals[0]);
            let ch0_plot = TerminalSpectrumDisplay::render_spectral_line(
                &ch0_psd,
                center_hz,
                bw_hz,
                &format!("Antenna 0 Individual Channel PSD (N={})", cli.n_antennas),
            );
            let _ = writeln!(lock, "{}", ch0_plot);
        }
    }

    info!("=== Simulation Complete (All buffers SIMD-aligned) ===");
}

fn run_benchmark(cli: &Cli) {
    let config = BeamformerConfig {
        n_antennas: cli.n_antennas,
        n_channels: cli.n_channels,
        n_time_samples: cli.n_time_samples,
        sample_rate_hz: cli.sample_rate,
        center_frequency_hz: cli.center_freq,
        bandwidth_hz: cli.bandwidth,
    };

    let array = build_array(
        cli.n_antennas,
        cli.array_radius,
        cli.array_lat,
        cli.array_lon,
        100.0,
    );
    let source = EquatorialCoords::new(cli.source_ra, cli.source_dec);
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    let lst = Lst::from_unix_epoch(now, cli.array_lon.to_radians());

    let delays = DelayEngine::compute_delays(
        &array,
        &source,
        lst,
        config.sample_rate_hz,
        config.center_frequency_hz,
    );

    info!("Benchmark: {} antennas × {} samples × {} channels",
           cli.n_antennas, cli.n_time_samples, cli.n_channels);
    info!("  SIMD alignment: {} bytes (AVX-512)", SIMD_ALIGN);

    let raw = generate_test_signal(cli.n_antennas, cli.n_time_samples, &config, &delays);
    for (i, s) in raw.iter().enumerate() {
        assert_eq!(
            s.as_ptr() as usize % SIMD_ALIGN, 0,
            "ANT{} alignment failed!", i
        );
    }
    info!("  All {} input buffers confirmed {}B-aligned", raw.len(), SIMD_ALIGN);

    let weights = BeamformingWeights::uniform(cli.n_antennas);
    assert_eq!(
        weights.weights.as_ptr() as usize % SIMD_ALIGN, 0,
        "weights alignment failed!"
    );
    info!("  Beamform weights: {}B-aligned", SIMD_ALIGN);

    const N_ITERS: usize = 100;
    let start = Instant::now();
    let mut last_beam_addr: usize = 0;
    for _ in 0..N_ITERS {
        let out = BeamformerKernel::beamform(&raw, &weights);
        last_beam_addr = out.as_ptr() as usize;
    }
    let elapsed = start.elapsed();
    let avg_us = elapsed.as_micros() as f64 / N_ITERS as f64;
    let total_ops = cli.n_antennas * cli.n_time_samples;
    let gflops = (total_ops as f64 * 8.0 * N_ITERS as f64) / elapsed.as_secs_f64() / 1e9;

    info!("  Beam output: {:#018x} (mod {} = {})",
          last_beam_addr, SIMD_ALIGN, last_beam_addr % SIMD_ALIGN);
    assert_eq!(
        last_beam_addr % SIMD_ALIGN, 0,
        "beam output alignment violated!"
    );
    info!("  Avg beamform time: {:.1} µs/iter", avg_us);
    info!("  Compute: {:.2} GFLOPS", gflops);
    info!("  Data rate: {:.2} GB/s",
           (total_ops as f64 * 16.0 * N_ITERS as f64) / elapsed.as_secs_f64() / 1e9);

    let test_pkt = {
        let mut pkt = Vec::new();
        let word0: u32 = (0x1u32 << 28) | (0x0 << 27) | (0x0 << 26)
            | (0x1 << 22) | (0x0 << 20) | (0x0 << 16) | 20;
        pkt.extend_from_slice(&word0.to_be_bytes());
        pkt.extend_from_slice(&0x0000_0001u32.to_be_bytes());
        pkt.extend_from_slice(&12345u32.to_be_bytes());
        pkt.extend_from_slice(&0u32.to_be_bytes());
        for i in 0..16u32 {
            pkt.extend_from_slice(&i.to_le_bytes());
        }
        pkt
    };

    const VITA_ITERS: usize = 1_000_000;
    let start = Instant::now();
    let mut last_iq_addr: usize = 0;
    for _ in 0..VITA_ITERS {
        let iq = Vita49Packet::parse(&test_pkt).unwrap().extract_iq_f32();
        last_iq_addr = iq.as_ptr() as usize;
    }
    let elapsed = start.elapsed();
    let avg_ns = elapsed.as_nanos() as f64 / VITA_ITERS as f64;
    info!("  VITA49 parse + IQ extract: {:.1} ns/packet", avg_ns);
    info!("  IQ buffer: {:#018x} (mod {} = {})",
          last_iq_addr, SIMD_ALIGN, last_iq_addr % SIMD_ALIGN);
    assert_eq!(
        last_iq_addr % SIMD_ALIGN, 0,
        "VITA49 IQ buffer alignment violated!"
    );

    info!("  ✅ ALL ALIGNMENT CHECKS PASSED");
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .format_timestamp_millis()
        .init();

    let cli = Cli::parse();

    if cli.benchmark {
        run_benchmark(&cli);
        return;
    }

    if cli.simulate {
        run_simulation(&cli);
        return;
    }

    info!("Mimir Beamformer Core v0.1.0 — Starting production pipeline (SIMD aligned)");

    let config = BeamformerConfig {
        n_antennas: cli.n_antennas,
        n_channels: cli.n_channels,
        n_time_samples: cli.n_time_samples,
        sample_rate_hz: cli.sample_rate,
        center_frequency_hz: cli.center_freq,
        bandwidth_hz: cli.bandwidth,
    };

    let array = build_array(
        cli.n_antennas,
        cli.array_radius,
        cli.array_lat,
        cli.array_lon,
        100.0,
    );
    let source = EquatorialCoords::new(cli.source_ra, cli.source_dec);
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    let lst = Lst::from_unix_epoch(now, cli.array_lon.to_radians());

    match io_uring_plane::UringStreamPool::new(io_uring_plane::UringStreamConfig {
        device_path: cli.device.clone(),
        depth: cli.ring_depth,
        block_size: cli.block_size,
        ring_count: cli.ring_count,
    }) {
        Ok(mut pool) => {
            info!(
                "io_uring pool initialized: {} planes, depth {}, block {}",
                cli.ring_count, cli.ring_depth, cli.block_size
            );

            if let Err(e) = pool.parallel_stream(|offset, data| {
                let packets = Vita49BatchParser::parse_stream(data);
                let n_packets = packets.len();

                let mut all_iq: Vec<IqBuffer<ALIGN_AVX512>> = Vec::new();
                for result in packets {
                    match result {
                        Ok(pkt) => {
                            let iq = pkt.extract_iq_f32();
                            assert_aligned(iq.as_ptr(), ALIGN_AVX512);
                            if !iq.is_empty() {
                                all_iq.push(iq);
                            }
                        }
                        Err(e) => {
                            warn!("VITA49 parse error at offset {}: {}", offset, e);
                        }
                    }
                }

                if !all_iq.is_empty() {
                    let delays = DelayEngine::compute_delays(
                        &array,
                        &source,
                        lst,
                        config.sample_rate_hz,
                        config.center_frequency_hz,
                    );

                    let weights = BeamformingWeights::from_delays(
                        &delays
                            .iter()
                            .map(|d| {
                                beamformer::DelayLineCoeffs::from_geometric_delay(
                                    d, &config, lst, &source,
                                )
                            })
                            .collect::<Vec<_>>(),
                        &config,
                    );

                    assert_aligned(weights.weights.as_ptr(), ALIGN_AVX512);
                    for buf in &all_iq {
                        assert_aligned(buf.as_ptr(), ALIGN_AVX512);
                    }

                    let beam = BeamformerKernel::beamform(&all_iq, &weights);
                    assert_aligned(beam.as_ptr(), ALIGN_AVX512);
                    let power = BeamformerKernel::compute_output_power(&beam);

                    info!(
                        "[offset={:#010x}] {} packets, {} IQ streams, beam power: {:.6e}",
                        offset, n_packets, all_iq.len(), power
                    );

                    if all_iq.len() >= 4 && beam.len() >= 1024 {
                        let mut engine = FourierEngine::new();
                        let (clean_psd, _) = RfiMitigation::hybrid_rfi_clean(
                            &mut engine,
                            &beam,
                            cli.rfi_median_window,
                            cli.rfi_sigma,
                        );
                        let title = format!(
                            "★ LIVE STREAM @ offset {:#010x} ★  RA={:.2}h Dec={:+.2}°  Beam Power Spectrum",
                            offset, cli.source_ra, cli.source_dec
                        );
                        let plot = TerminalSpectrumDisplay::render_spectral_line(
                            &clean_psd,
                            config.center_frequency_hz,
                            config.bandwidth_hz,
                            &title,
                        );
                        let stdout = std::io::stdout();
                        let mut lock = stdout.lock();
                        let _ = writeln!(lock, "\n{}", plot);
                    }
                }
            }) {
                error!("Streaming I/O error: {}", e);
            }
        }
        Err(e) => {
            error!("Failed to initialize io_uring pool: {}", e);
            error!("Falling back to simulation mode...");
            run_simulation(&cli);
        }
    }

    info!("Mimir Beamformer Core — Pipeline terminated");
}
