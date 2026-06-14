use std::f64::consts::PI;

use num_complex::Complex64;
use num_traits::Zero;

use crate::aligned_alloc::{
    ALIGN_AVX512, F64Buffer, IqBuffer, assert_aligned,
};
use crate::geometry::{AntennaArray, DelayEngine, EquatorialCoords, GeometricDelay, Lst};

pub const SIMD_ALIGN: usize = ALIGN_AVX512;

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
    pub fine_phase_per_channel: F64Buffer<ALIGN_AVX512>,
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
        let mut fine_phases = F64Buffer::<ALIGN_AVX512>::with_capacity(config.n_channels);
        for ch in 0..config.n_channels {
            let freq = config.channel_frequency(ch);
            let frac_delay = delay.delay_secs - (coarse as f64 / config.sample_rate_hz);
            let phase = -2.0 * PI * freq * frac_delay;
            fine_phases.push(phase);
        }
        assert_aligned(fine_phases.as_ptr(), ALIGN_AVX512);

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
    pub fn apply_coarse_delay(
        iq_data: &IqBuffer<ALIGN_AVX512>,
        delay_samples: i64,
    ) -> IqBuffer<ALIGN_AVX512> {
        assert_aligned(iq_data.as_ptr(), ALIGN_AVX512);
        if delay_samples == 0 {
            return iq_data.clone();
        }
        let n = iq_data.len();
        let mut output = IqBuffer::<ALIGN_AVX512>::zeros(n);
        assert_aligned(output.as_ptr(), ALIGN_AVX512);

        if delay_samples > 0 {
            let d = delay_samples as usize;
            if d < n {
                output.as_mut_slice()[d..].copy_from_slice(&iq_data.as_slice()[..n - d]);
            }
        } else {
            let d = (-delay_samples) as usize;
            if d < n {
                output.as_mut_slice()[..n - d].copy_from_slice(&iq_data.as_slice()[d..]);
            }
        }

        output
    }

    pub fn apply_fine_phase_correction(
        data: &mut IqBuffer<ALIGN_AVX512>,
        phase_per_channel: &F64Buffer<ALIGN_AVX512>,
        n_channels: usize,
        n_time: usize,
    ) {
        assert_aligned(data.as_ptr(), ALIGN_AVX512);
        assert_aligned(phase_per_channel.as_ptr(), ALIGN_AVX512);
        let samples_per_channel = n_time;
        let dslice = data.as_mut_slice();
        let pslice = phase_per_channel.as_slice();
        for ch in 0..n_channels {
            if ch >= pslice.len() {
                break;
            }
            let phase = pslice[ch];
            let rotator = Complex64::from_polar(1.0, phase);
            let start = ch * samples_per_channel;
            let end = (start + samples_per_channel).min(dslice.len());
            for s in start..end {
                dslice[s] = dslice[s] * rotator;
            }
        }
    }

    pub fn apply_fringe_stopping(
        data: &mut IqBuffer<ALIGN_AVX512>,
        base_phase: f64,
        _sample_rate: f64,
    ) {
        assert_aligned(data.as_ptr(), ALIGN_AVX512);
        let dslice = data.as_mut_slice();
        let phase_inc = base_phase / dslice.len() as f64;
        for (i, sample) in dslice.iter_mut().enumerate() {
            let phase = base_phase + (i as f64) * phase_inc;
            let rotator = Complex64::from_polar(1.0, phase);
            *sample = *sample * rotator;
        }
    }
}

#[derive(Debug, Clone)]
pub struct BeamformingWeights {
    pub weights: IqBuffer<ALIGN_AVX512>,
    pub n_antennas: usize,
}

impl BeamformingWeights {
    pub fn uniform(n_antennas: usize) -> Self {
        let mut weights = IqBuffer::<ALIGN_AVX512>::with_capacity(n_antennas);
        for _ in 0..n_antennas {
            weights.push(Complex64::new(1.0, 0.0));
        }
        assert_aligned(weights.as_ptr(), ALIGN_AVX512);
        BeamformingWeights {
            weights,
            n_antennas,
        }
    }

    pub fn from_delays(delays: &[DelayLineCoeffs], config: &BeamformerConfig) -> Self {
        let n = delays.len();
        let mut weights = IqBuffer::<ALIGN_AVX512>::with_capacity(n);
        for dl in delays {
            let total_phase = if dl.fine_phase_per_channel.is_empty() {
                dl.fringe_stopping_phase
            } else {
                let mid = (config.n_channels / 2).min(dl.fine_phase_per_channel.len() - 1);
                dl.fine_phase_per_channel[mid] + dl.fringe_stopping_phase
            };
            weights.push(Complex64::from_polar(1.0, total_phase));
        }
        assert_aligned(weights.as_ptr(), ALIGN_AVX512);
        BeamformingWeights {
            weights,
            n_antennas: n,
        }
    }

    pub fn conjugate(&self) -> Self {
        let n = self.weights.len();
        let mut weights = IqBuffer::<ALIGN_AVX512>::with_capacity(n);
        for w in self.weights.as_slice() {
            weights.push(w.conj());
        }
        assert_aligned(weights.as_ptr(), ALIGN_AVX512);
        BeamformingWeights {
            weights,
            n_antennas: self.n_antennas,
        }
    }
}

pub struct BeamformerKernel;

impl BeamformerKernel {
    pub fn beamform(
        channel_data: &[IqBuffer<ALIGN_AVX512>],
        weights: &BeamformingWeights,
    ) -> IqBuffer<ALIGN_AVX512> {
        let n_antennas = channel_data.len();
        if n_antennas == 0 {
            return IqBuffer::<ALIGN_AVX512>::new();
        }
        let n_samples = channel_data[0].len();

        let mut output = IqBuffer::<ALIGN_AVX512>::zeros(n_samples);
        assert_aligned(output.as_ptr(), ALIGN_AVX512);

        let out_slice = output.as_mut_slice();
        let w_slice = weights.weights.as_slice();

        for (ant_idx, ant_data) in channel_data.iter().enumerate() {
            if ant_idx >= weights.n_antennas {
                break;
            }
            assert_aligned(ant_data.as_ptr(), ALIGN_AVX512);
            let w_conj = w_slice[ant_idx].conj();
            let in_slice = ant_data.as_slice();
            for (s, sample) in in_slice.iter().enumerate().take(n_samples) {
                out_slice[s] += w_conj * sample;
            }
        }

        output
    }

    pub fn beamform_channelized(
        antenna_channel_data: &[Vec<IqBuffer<ALIGN_AVX512>>],
        weights: &BeamformingWeights,
        n_channels: usize,
        n_time: usize,
    ) -> Vec<IqBuffer<ALIGN_AVX512>> {
        let mut output = Vec::with_capacity(n_channels);
        for _ in 0..n_channels {
            let mut ch = IqBuffer::<ALIGN_AVX512>::zeros(n_time);
            assert_aligned(ch.as_ptr(), ALIGN_AVX512);
            output.push(ch);
        }

        let w_slice = weights.weights.as_slice();
        for (ant_idx, ant_channels) in antenna_channel_data.iter().enumerate() {
            if ant_idx >= weights.n_antennas {
                break;
            }
            let w_conj = w_slice[ant_idx].conj();
            for (ch, ch_data) in ant_channels.iter().enumerate().take(n_channels) {
                assert_aligned(ch_data.as_ptr(), ALIGN_AVX512);
                let in_slice = ch_data.as_slice();
                let out_slice = output[ch].as_mut_slice();
                for (t, sample) in in_slice.iter().enumerate().take(n_time) {
                    out_slice[t] += w_conj * sample;
                }
            }
        }

        output
    }

    pub fn compute_output_power(beam: &IqBuffer<ALIGN_AVX512>) -> f64 {
        assert_aligned(beam.as_ptr(), ALIGN_AVX512);
        let s: f64 = beam.as_slice().iter().map(|s| s.norm_sqr()).sum();
        s / beam.len() as f64
    }

    pub fn compute_snr(
        beam_on: &IqBuffer<ALIGN_AVX512>,
        beam_off: &IqBuffer<ALIGN_AVX512>,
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
    ) -> Vec<IqBuffer<ALIGN_AVX512>> {
        let n_ant = delays.len();
        let n_freq = frequencies.len();
        let mut matrix = Vec::with_capacity(n_freq);

        for (fi, &freq) in frequencies.iter().enumerate() {
            let mut row = IqBuffer::<ALIGN_AVX512>::with_capacity(n_ant);
            for (_ai, delay) in delays.iter().enumerate() {
                let phase = -2.0 * PI * freq * delay.delay_secs;
                row.push(Complex64::from_polar(1.0, phase));
            }
            assert_aligned(row.as_ptr(), ALIGN_AVX512);
            matrix.push(row);
        }

        matrix
    }

    pub fn apply_matrix(
        matrix: &[IqBuffer<ALIGN_AVX512>],
        input: &[IqBuffer<ALIGN_AVX512>],
        n_channels: usize,
        n_antennas: usize,
        n_time: usize,
    ) -> Vec<IqBuffer<ALIGN_AVX512>> {
        let mut output = Vec::with_capacity(n_channels);
        for _ in 0..n_channels {
            let mut ch = IqBuffer::<ALIGN_AVX512>::zeros(n_time);
            assert_aligned(ch.as_ptr(), ALIGN_AVX512);
            output.push(ch);
        }

        for ch in 0..n_channels {
            if ch >= matrix.len() || ch >= input.len() {
                break;
            }
            assert_aligned(matrix[ch].as_ptr(), ALIGN_AVX512);
            let m_row = matrix[ch].as_slice();
            let out_slice = output[ch].as_mut_slice();
            for t in 0..n_time {
                let mut acc = Complex64::zero();
                for a in 0..n_antennas {
                    if a < m_row.len() && a < input.len() {
                        let w_conj = m_row[a].conj();
                        assert_aligned(input[a].as_ptr(), ALIGN_AVX512);
                        let in_slice = input[a].as_slice();
                        if t < in_slice.len() {
                            acc += w_conj * in_slice[t];
                        }
                    }
                }
                out_slice[t] = acc;
            }
        }

        output
    }

    pub fn full_pipeline(
        array: &AntennaArray,
        source: &EquatorialCoords,
        lst: Lst,
        config: &BeamformerConfig,
        raw_iq: &[IqBuffer<ALIGN_AVX512>],
    ) -> IqBuffer<ALIGN_AVX512> {
        let delays = DelayEngine::compute_delays(
            array,
            source,
            lst,
            config.sample_rate_hz,
            config.center_frequency_hz,
        );

        let mut corrected: Vec<IqBuffer<ALIGN_AVX512>> = Vec::with_capacity(raw_iq.len());

        for (ant_idx, iq_stream) in raw_iq.iter().enumerate() {
            let mut data = iq_stream.clone();

            if ant_idx < delays.len() {
                let coarse_corrected = DigitalDelayLine::apply_coarse_delay(
                    &data,
                    -delays[ant_idx].delay_samples,
                );
                data = coarse_corrected;

                let phases = {
                    let coarse = delays[ant_idx].delay_samples;
                    let frac_delay = delays[ant_idx].delay_secs
                        - (coarse as f64 / config.sample_rate_hz);
                    let mut phases = F64Buffer::<ALIGN_AVX512>::with_capacity(config.n_channels);
                    for ch in 0..config.n_channels {
                        let freq = config.channel_frequency(ch);
                        let phase = -2.0 * PI * freq * frac_delay;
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

            corrected.push(data);
        }

        let weights = BeamformingWeights::from_delays(
            &delays
                .iter()
                .map(|d| DelayLineCoeffs::from_geometric_delay(d, config, lst, source))
                .collect::<Vec<_>>(),
            config,
        );

        BeamformerKernel::beamform(&corrected, &weights)
    }
}

trait PhaseRadPhases {
    fn phase_rad_phases(&self, config: &BeamformerConfig) -> F64Buffer<ALIGN_AVX512>;
}

impl PhaseRadPhases for GeometricDelay {
    fn phase_rad_phases(&self, config: &BeamformerConfig) -> F64Buffer<ALIGN_AVX512> {
        let coarse = self.delay_samples;
        let frac_delay = self.delay_secs - (coarse as f64 / config.sample_rate_hz);
        let mut phases = F64Buffer::<ALIGN_AVX512>::with_capacity(config.n_channels);
        for ch in 0..config.n_channels {
            let freq = config.channel_frequency(ch);
            let phase = -2.0 * PI * freq * frac_delay;
            phases.push(phase);
        }
        assert_aligned(phases.as_ptr(), ALIGN_AVX512);
        phases
    }
}

pub struct SpectrumEstimator;

impl SpectrumEstimator {
    pub fn power_spectrum(beam: &[IqBuffer<ALIGN_AVX512>]) -> F64Buffer<ALIGN_AVX512> {
        let mut spec = F64Buffer::<ALIGN_AVX512>::with_capacity(beam.len());
        for ch in beam {
            assert_aligned(ch.as_ptr(), ALIGN_AVX512);
            let n = ch.len() as f64;
            let s: f64 = ch.as_slice().iter().map(|s| s.norm_sqr()).sum();
            spec.push(s / n);
        }
        assert_aligned(spec.as_ptr(), ALIGN_AVX512);
        spec
    }

    pub fn cross_spectrum(
        a: &IqBuffer<ALIGN_AVX512>,
        b: &IqBuffer<ALIGN_AVX512>,
    ) -> IqBuffer<ALIGN_AVX512> {
        assert_aligned(a.as_ptr(), ALIGN_AVX512);
        assert_aligned(b.as_ptr(), ALIGN_AVX512);
        let n = a.len().min(b.len());
        let mut out = IqBuffer::<ALIGN_AVX512>::with_capacity(n);
        let a_s = a.as_slice();
        let b_s = b.as_slice();
        for i in 0..n {
            out.push(a_s[i] * b_s[i].conj());
        }
        assert_aligned(out.as_ptr(), ALIGN_AVX512);
        out
    }

    pub fn integrate_spectrum(
        spec: &F64Buffer<ALIGN_AVX512>,
        n_avg: usize,
    ) -> F64Buffer<ALIGN_AVX512> {
        assert_aligned(spec.as_ptr(), ALIGN_AVX512);
        let s = spec.as_slice();
        let n_out = s.len().div_ceil(n_avg);
        let mut out = F64Buffer::<ALIGN_AVX512>::with_capacity(n_out);
        for chunk in s.chunks(n_avg) {
            let avg = chunk.iter().sum::<f64>() / chunk.len() as f64;
            out.push(avg);
        }
        assert_aligned(out.as_ptr(), ALIGN_AVX512);
        out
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

    fn align_check<T>(ptr: *const T) {
        let addr = ptr as usize;
        assert!(
            addr % SIMD_ALIGN == 0,
            "memory alignment violated: addr={:#018x}, align={}, mod={}",
            addr, SIMD_ALIGN, addr % SIMD_ALIGN
        );
    }

    #[test]
    fn test_coarse_delay() {
        let mut data = IqBuffer::<SIMD_ALIGN>::with_capacity(8);
        for i in 0..8 {
            data.push(Complex64::new(i as f64, 0.0));
        }
        align_check(data.as_ptr());
        let shifted = DigitalDelayLine::apply_coarse_delay(&data, 2);
        align_check(shifted.as_ptr());
        assert_eq!(shifted[2], Complex64::new(0.0, 0.0));
        assert_eq!(shifted[3], Complex64::new(1.0, 0.0));
    }

    #[test]
    fn test_beamform_uniform() {
        let config = make_test_config();
        let n = config.n_time_samples;
        let mut ch1 = IqBuffer::<SIMD_ALIGN>::with_capacity(n);
        let mut ch2 = IqBuffer::<SIMD_ALIGN>::with_capacity(n);
        for _ in 0..n {
            ch1.push(Complex64::new(1.0, 0.0));
            ch2.push(Complex64::new(1.0, 0.0));
        }
        align_check(ch1.as_ptr());
        align_check(ch2.as_ptr());
        let weights = BeamformingWeights::uniform(2);
        align_check(weights.weights.as_ptr());
        let result = BeamformerKernel::beamform(&[ch1, ch2], &weights);
        align_check(result.as_ptr());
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
        for row in &mat {
            align_check(row.as_ptr());
        }
        assert!((mat[0][0].norm() - 1.0).abs() < 1e-10);
        assert!((mat[0][1].norm() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_weight_alignment() {
        let n = 1024;
        let weights = BeamformingWeights::uniform(n);
        let addr = weights.weights.as_ptr() as usize;
        assert_eq!(addr % SIMD_ALIGN, 0);
    }
}
