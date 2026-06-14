use std::f64::consts::PI;

use num_complex::Complex64;
use num_traits::Zero;

use crate::geometry::{AntennaArray, DelayEngine, EquatorialCoords, GeometricDelay, Lst};

#[derive(Debug, Clone)]
pub struct BeamformerConfig {
    pub n_antennas: usize,
    pub n_channels: usize,
    pub n_time_samples: usize,
    pub sample_rate_hz: f64,
    pub center_frequency_hz: f64,
    pub bandwidth_hz: f64,
}

impl BeamformerConfig {
    pub fn channel_width(&self) -> f64 {
        self.bandwidth_hz / self.n_channels as f64
    }

    pub fn channel_frequency(&self, ch: usize) -> f64 {
        self.center_frequency_hz - self.bandwidth_hz / 2.0
            + (ch as f64 + 0.5) * self.channel_width()
    }
}

#[derive(Debug, Clone)]
pub struct DelayLineCoeffs {
    pub antenna_id: usize,
    pub coarse_delay_samples: i64,
    pub fine_phase_per_channel: Vec<f64>,
    pub fringe_stopping_phase: f64,
}

impl DelayLineCoeffs {
    pub fn from_geometric_delay(
        delay: &GeometricDelay,
        config: &BeamformerConfig,
        lst: Lst,
        source: &EquatorialCoords,
    ) -> Self {
        let coarse = delay.delay_samples;
        let mut fine_phases = Vec::with_capacity(config.n_channels);
        for ch in 0..config.n_channels {
            let freq = config.channel_frequency(ch);
            let frac_delay = delay.delay_secs - (coarse as f64 / config.sample_rate_hz);
            let phase = -2.0 * PI * freq * frac_delay;
            fine_phases.push(phase);
        }

        let ha = lst.rad() - source.ra_rad();
        let s = [
            ha.cos() * source.dec_rad().cos(),
            ha.sin() * source.dec_rad().cos(),
            source.dec_rad().sin(),
        ];
        let dot = delay.baseline[0] * s[0] + delay.baseline[1] * s[1] + delay.baseline[2] * s[2];
        let fringe = -2.0 * PI * config.center_frequency_hz * dot / 299_792_458.0;

        DelayLineCoeffs {
            antenna_id: delay.antenna_id,
            coarse_delay_samples: coarse,
            fine_phase_per_channel: fine_phases,
            fringe_stopping_phase: fringe,
        }
    }
}

pub struct DigitalDelayLine;

impl DigitalDelayLine {
    pub fn apply_coarse_delay(iq_data: &[Complex64], delay_samples: i64) -> Vec<Complex64> {
        if delay_samples == 0 {
            return iq_data.to_vec();
        }
        let n = iq_data.len();
        let mut output = vec![Complex64::zero(); n];

        if delay_samples > 0 {
            let d = delay_samples as usize;
            if d < n {
                output[d..].copy_from_slice(&iq_data[..n - d]);
            }
        } else {
            let d = (-delay_samples) as usize;
            if d < n {
                output[..n - d].copy_from_slice(&iq_data[d..]);
            }
        }

        output
    }

    pub fn apply_fine_phase_correction(
        data: &mut [Complex64],
        phase_per_channel: &[f64],
        n_channels: usize,
        n_time: usize,
    ) {
        let samples_per_channel = n_time;
        for ch in 0..n_channels {
            if ch >= phase_per_channel.len() {
                break;
            }
            let phase = phase_per_channel[ch];
            let rotator = Complex64::from_polar(1.0, phase);
            let start = ch * samples_per_channel;
            let end = (start + samples_per_channel).min(data.len());
            for s in start..end {
                data[s] = data[s] * rotator;
            }
        }
    }

    pub fn apply_fringe_stopping(data: &mut [Complex64], base_phase: f64, _sample_rate: f64) {
        let phase_inc = base_phase / data.len() as f64;
        for (i, sample) in data.iter_mut().enumerate() {
            let phase = base_phase + (i as f64) * phase_inc;
            let rotator = Complex64::from_polar(1.0, phase);
            *sample = *sample * rotator;
        }
    }
}

#[derive(Debug, Clone)]
pub struct BeamformingWeights {
    pub weights: Vec<Complex64>,
    pub n_antennas: usize,
}

impl BeamformingWeights {
    pub fn uniform(n_antennas: usize) -> Self {
        BeamformingWeights {
            weights: vec![Complex64::new(1.0, 0.0); n_antennas],
            n_antennas,
        }
    }

    pub fn from_delays(delays: &[DelayLineCoeffs], config: &BeamformerConfig) -> Self {
        let n = delays.len();
        let mut weights = Vec::with_capacity(n);
        for dl in delays {
            let total_phase = if dl.fine_phase_per_channel.is_empty() {
                dl.fringe_stopping_phase
            } else {
                dl.fine_phase_per_channel[config.n_channels / 2] + dl.fringe_stopping_phase
            };
            weights.push(Complex64::from_polar(1.0, total_phase));
        }
        BeamformingWeights {
            weights,
            n_antennas: n,
        }
    }

    pub fn conjugate(&self) -> Self {
        BeamformingWeights {
            weights: self.weights.iter().map(|w| w.conj()).collect(),
            n_antennas: self.n_antennas,
        }
    }
}

pub struct BeamformerKernel;

impl BeamformerKernel {
    pub fn beamform(
        channel_data: &[Vec<Complex64>],
        weights: &BeamformingWeights,
    ) -> Vec<Complex64> {
        let n_antennas = channel_data.len();
        if n_antennas == 0 {
            return Vec::new();
        }
        let n_samples = channel_data[0].len();

        let mut output = vec![Complex64::zero(); n_samples];
        for (ant_idx, ant_data) in channel_data.iter().enumerate() {
            if ant_idx >= weights.n_antennas {
                break;
            }
            let w = weights.weights[ant_idx];
            let w_conj = w.conj();
            for (s, sample) in ant_data.iter().enumerate().take(n_samples) {
                output[s] += w_conj * sample;
            }
        }

        output
    }

    pub fn beamform_channelized(
        antenna_channel_data: &[Vec<Vec<Complex64>>],
        weights: &BeamformingWeights,
        n_channels: usize,
        n_time: usize,
    ) -> Vec<Vec<Complex64>> {
        let mut output = vec![vec![Complex64::zero(); n_time]; n_channels];

        for (ant_idx, ant_channels) in antenna_channel_data.iter().enumerate() {
            if ant_idx >= weights.n_antennas {
                break;
            }
            let w_conj = weights.weights[ant_idx].conj();
            for (ch, ch_data) in ant_channels.iter().enumerate().take(n_channels) {
                for (t, sample) in ch_data.iter().enumerate().take(n_time) {
                    output[ch][t] += w_conj * sample;
                }
            }
        }

        output
    }

    pub fn compute_output_power(beam: &[Complex64]) -> f64 {
        beam.iter().map(|s| s.norm_sqr()).sum::<f64>() / beam.len() as f64
    }

    pub fn compute_snr(
        beam_on: &[Complex64],
        beam_off: &[Complex64],
    ) -> f64 {
        let p_on = Self::compute_output_power(beam_on);
        let p_off = Self::compute_output_power(beam_off);
        if p_off <= 0.0 {
            return 0.0;
        }
        (p_on - p_off) / p_off
    }
}

pub struct HomogeneousMatrixCore;

impl HomogeneousMatrixCore {
    pub fn build_phase_rotation_matrix(
        delays: &[GeometricDelay],
        frequencies: &[f64],
    ) -> Vec<Vec<Complex64>> {
        let n_ant = delays.len();
        let n_freq = frequencies.len();
        let mut matrix = vec![vec![Complex64::zero(); n_ant]; n_freq];

        for (fi, &freq) in frequencies.iter().enumerate() {
            for (ai, delay) in delays.iter().enumerate() {
                let phase = -2.0 * PI * freq * delay.delay_secs;
                matrix[fi][ai] = Complex64::from_polar(1.0, phase);
            }
        }

        matrix
    }

    pub fn apply_matrix(
        matrix: &[Vec<Complex64>],
        input: &[Vec<Complex64>],
        n_channels: usize,
        n_antennas: usize,
        n_time: usize,
    ) -> Vec<Vec<Complex64>> {
        let mut output = vec![vec![Complex64::zero(); n_time]; n_channels];

        for ch in 0..n_channels {
            if ch >= matrix.len() || ch >= input.len() {
                break;
            }
            for t in 0..n_time {
                if t >= input[ch].len() {
                    break;
                }
                let mut acc = Complex64::zero();
                for a in 0..n_antennas {
                    if a < matrix[ch].len() && a < input.len() {
                        let w_conj = matrix[ch][a].conj();
                        if t < input[a].len() {
                            acc += w_conj * input[a][t];
                        }
                    }
                }
                output[ch][t] = acc;
            }
        }

        output
    }

    pub fn full_pipeline(
        array: &AntennaArray,
        source: &EquatorialCoords,
        lst: Lst,
        config: &BeamformerConfig,
        raw_iq: &[Vec<Complex64>],
    ) -> Vec<Complex64> {
        let delays = DelayEngine::compute_delays(
            array,
            source,
            lst,
            config.sample_rate_hz,
            config.center_frequency_hz,
        );

        let mut corrected: Vec<Vec<Complex64>> = Vec::with_capacity(raw_iq.len());

        for (ant_idx, iq_stream) in raw_iq.iter().enumerate() {
            let mut data = iq_stream.clone();

            if ant_idx < delays.len() {
                let coarse_corrected = DigitalDelayLine::apply_coarse_delay(
                    &data,
                    -delays[ant_idx].delay_samples,
                );
                data = coarse_corrected;

                DigitalDelayLine::apply_fine_phase_correction(
                    &mut data,
                    &delays[ant_idx].phase_rad_phases(config),
                    config.n_channels,
                    config.n_time_samples,
                );
            }

            corrected.push(data);
        }

        let weights = BeamformingWeights::from_delays(
            &delays
                .iter()
                .map(|d| {
                    DelayLineCoeffs::from_geometric_delay(d, config, lst, source)
                })
                .collect::<Vec<_>>(),
            config,
        );

        BeamformerKernel::beamform(&corrected, &weights)
    }
}

trait PhaseRadPhases {
    fn phase_rad_phases(&self, config: &BeamformerConfig) -> Vec<f64>;
}

impl PhaseRadPhases for GeometricDelay {
    fn phase_rad_phases(&self, config: &BeamformerConfig) -> Vec<f64> {
        let coarse = self.delay_samples;
        let frac_delay = self.delay_secs - (coarse as f64 / config.sample_rate_hz);
        let mut phases = Vec::with_capacity(config.n_channels);
        for ch in 0..config.n_channels {
            let freq = config.channel_frequency(ch);
            let phase = -2.0 * PI * freq * frac_delay;
            phases.push(phase);
        }
        phases
    }
}

pub struct SpectrumEstimator;

impl SpectrumEstimator {
    pub fn power_spectrum(beam: &[Vec<Complex64>]) -> Vec<f64> {
        beam.iter()
            .map(|ch| {
                let n = ch.len() as f64;
                ch.iter().map(|s| s.norm_sqr()).sum::<f64>() / n
            })
            .collect()
    }

    pub fn cross_spectrum(a: &[Complex64], b: &[Complex64]) -> Vec<Complex64> {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| x * y.conj())
            .collect()
    }

    pub fn integrate_spectrum(spec: &[f64], n_avg: usize) -> Vec<f64> {
        spec.chunks(n_avg)
            .map(|chunk| chunk.iter().sum::<f64>() / chunk.len() as f64)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_config() -> BeamformerConfig {
        BeamformerConfig {
            n_antennas: 2,
            n_channels: 4,
            n_time_samples: 1024,
            sample_rate_hz: 1e9,
            center_frequency_hz: 1.4e9,
            bandwidth_hz: 400e6,
        }
    }

    #[test]
    fn test_coarse_delay() {
        let data: Vec<Complex64> = (0..8).map(|i| Complex64::new(i as f64, 0.0)).collect();
        let shifted = DigitalDelayLine::apply_coarse_delay(&data, 2);
        assert_eq!(shifted[2], Complex64::new(0.0, 0.0));
        assert_eq!(shifted[3], Complex64::new(1.0, 0.0));
    }

    #[test]
    fn test_beamform_uniform() {
        let config = make_test_config();
        let n = config.n_time_samples;
        let ch1 = vec![Complex64::new(1.0, 0.0); n];
        let ch2 = vec![Complex64::new(1.0, 0.0); n];
        let weights = BeamformingWeights::uniform(2);
        let result = BeamformerKernel::beamform(&[ch1, ch2], &weights);
        assert!((result[0].re - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_phase_rotation_matrix() {
        let d0 = GeometricDelay {
            antenna_id: 0,
            delay_secs: 0.0,
            delay_samples: 0,
            phase_rad: 0.0,
            baseline: [0.0, 0.0, 0.0],
        };
        let d1 = GeometricDelay {
            antenna_id: 1,
            delay_secs: 1e-9,
            delay_samples: 1,
            phase_rad: -2.0 * PI * 1.4e9 * 1e-9,
            baseline: [0.3, 0.0, 0.0],
        };
        let freqs = vec![1.4e9];
        let mat = HomogeneousMatrixCore::build_phase_rotation_matrix(&[d0, d1], &freqs);
        assert!((mat[0][0].norm() - 1.0).abs() < 1e-10);
        assert!((mat[0][1].norm() - 1.0).abs() < 1e-10);
    }
}
