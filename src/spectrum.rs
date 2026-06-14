use std::f64::consts::PI;

use num_complex::Complex64;
use rustfft::{FftPlanner, num_traits::Zero};

use crate::aligned_alloc::{ALIGN_AVX512, IqBuffer, F64Buffer, assert_aligned};

pub struct FkDomain {
    pub data: Vec<IqBuffer<ALIGN_AVX512>>,
    pub n_channels: usize,
    pub n_freq_bins: usize,
    pub frequency_axis_hz: F64Buffer<ALIGN_AVX512>,
    pub wavenumber_axis: F64Buffer<ALIGN_AVX512>,
}

impl FkDomain {
    pub fn n_channels(&self) -> usize { self.n_channels }
    pub fn n_freq_bins(&self) -> usize { self.n_freq_bins }
}

pub struct FourierEngine {
    planner: FftPlanner<f64>,
}

impl FourierEngine {
    pub fn new() -> Self {
        FourierEngine {
            planner: FftPlanner::new(),
        }
    }

    pub fn fft_1d(&mut self, data: &mut IqBuffer<ALIGN_AVX512>, forward: bool) {
        assert_aligned(data.as_ptr(), ALIGN_AVX512);
        let n = data.len();
        if n == 0 {
            return;
        }
        let fft = if forward {
            self.planner.plan_fft_forward(n)
        } else {
            self.planner.plan_fft_inverse(n)
        };
        let slice = data.as_mut_slice();
        fft.process(slice);
        if !forward {
            let norm = 1.0 / n as f64;
            for s in slice.iter_mut() {
                *s = *s * norm;
            }
        }
    }

    pub fn fft_1d_real_to_hermitian(&mut self, real_data: &F64Buffer<ALIGN_AVX512>)
        -> IqBuffer<ALIGN_AVX512>
    {
        assert_aligned(real_data.as_ptr(), ALIGN_AVX512);
        let n = real_data.len();
        let mut complex = IqBuffer::<ALIGN_AVX512>::with_capacity(n);
        for &v in real_data.as_slice() {
            complex.push(Complex64::new(v, 0.0));
        }
        assert_aligned(complex.as_ptr(), ALIGN_AVX512);
        self.fft_1d(&mut complex, true);
        complex
    }

    pub fn fft_2d(
        &mut self,
        matrix: &mut [IqBuffer<ALIGN_AVX512>],
        n_rows: usize,
        n_cols: usize,
        forward: bool,
    ) {
        for row in 0..n_rows {
            if row < matrix.len() {
                self.fft_1d(&mut matrix[row], forward);
            }
        }

        let mut col_buf = IqBuffer::<ALIGN_AVX512>::zeros(n_rows);
        assert_aligned(col_buf.as_ptr(), ALIGN_AVX512);

        for col in 0..n_cols {
            for row in 0..n_rows {
                if row < matrix.len() && col < matrix[row].len() {
                    col_buf[row] = matrix[row][col];
                } else {
                    col_buf[row] = Complex64::zero();
                }
            }
            self.fft_1d(&mut col_buf, forward);
            for row in 0..n_rows {
                if row < matrix.len() && col < matrix[row].len() {
                    matrix[row][col] = col_buf[row];
                }
            }
        }
    }
}

impl Default for FourierEngine {
    fn default() -> Self { Self::new() }
}

pub struct PowerSpectrumEstimator;

impl PowerSpectrumEstimator {
    pub fn autocorrelation(
        signal: &IqBuffer<ALIGN_AVX512>,
        max_lag: usize,
    ) -> F64Buffer<ALIGN_AVX512> {
        assert_aligned(signal.as_ptr(), ALIGN_AVX512);
        let n = signal.len();
        let lags = max_lag.min(n - 1);
        let mut acf = F64Buffer::<ALIGN_AVX512>::zeros(lags + 1);
        assert_aligned(acf.as_ptr(), ALIGN_AVX512);
        let s = signal.as_slice();

        for lag in 0..=lags {
            let mut sum = Complex64::zero();
            for i in 0..n.saturating_sub(lag) {
                sum += s[i] * s[i + lag].conj();
            }
            acf[lag] = sum.norm();
        }
        acf
    }

    pub fn periodogram(
        engine: &mut FourierEngine,
        signal: &IqBuffer<ALIGN_AVX512>,
    ) -> F64Buffer<ALIGN_AVX512> {
        assert_aligned(signal.as_ptr(), ALIGN_AVX512);
        let n = signal.len();
        let mut spectrum = IqBuffer::<ALIGN_AVX512>::from_slice(signal.as_slice());
        assert_aligned(spectrum.as_ptr(), ALIGN_AVX512);

        Self::apply_hann_window(&mut spectrum);
        engine.fft_1d(&mut spectrum, true);

        let mut psd = F64Buffer::<ALIGN_AVX512>::zeros(n);
        assert_aligned(psd.as_ptr(), ALIGN_AVX512);
        let norm = 1.0 / (n as f64);
        for i in 0..n {
            psd[i] = spectrum[i].norm_sqr() * norm;
        }
        Self::fftshift_f64(&mut psd);
        psd
    }

    pub fn welch_method(
        engine: &mut FourierEngine,
        signal: &IqBuffer<ALIGN_AVX512>,
        seg_size: usize,
        overlap: f64,
    ) -> F64Buffer<ALIGN_AVX512> {
        assert_aligned(signal.as_ptr(), ALIGN_AVX512);
        let n = signal.len();
        let step = ((seg_size as f64) * (1.0 - overlap)).round() as usize;
        let n_segments = if step == 0 { 1 } else { (n - seg_size) / step + 1 };

        let mut avg_psd = F64Buffer::<ALIGN_AVX512>::zeros(seg_size);
        assert_aligned(avg_psd.as_ptr(), ALIGN_AVX512);

        let mut segment = IqBuffer::<ALIGN_AVX512>::zeros(seg_size);
        assert_aligned(segment.as_ptr(), ALIGN_AVX512);

        for seg_idx in 0..n_segments {
            let start = seg_idx * step;
            if start + seg_size > n {
                break;
            }
            for i in 0..seg_size {
                segment[i] = signal[start + i];
            }
            let seg_psd = Self::periodogram(engine, &segment);
            for i in 0..seg_size {
                avg_psd[i] += seg_psd[i];
            }
        }

        if n_segments > 0 {
            let inv_n = 1.0 / n_segments as f64;
            for v in avg_psd.as_mut_slice() {
                *v *= inv_n;
            }
        }

        avg_psd
    }

    pub fn cross_spectrum(
        engine: &mut FourierEngine,
        a: &IqBuffer<ALIGN_AVX512>,
        b: &IqBuffer<ALIGN_AVX512>,
    ) -> IqBuffer<ALIGN_AVX512> {
        assert_aligned(a.as_ptr(), ALIGN_AVX512);
        assert_aligned(b.as_ptr(), ALIGN_AVX512);
        let n = a.len().min(b.len());
        let mut fa = IqBuffer::<ALIGN_AVX512>::zeros(n);
        let mut fb = IqBuffer::<ALIGN_AVX512>::zeros(n);
        for i in 0..n {
            fa[i] = a[i];
            fb[i] = b[i];
        }
        Self::apply_hann_window(&mut fa);
        Self::apply_hann_window(&mut fb);
        engine.fft_1d(&mut fa, true);
        engine.fft_1d(&mut fb, true);

        let mut csd = IqBuffer::<ALIGN_AVX512>::zeros(n);
        assert_aligned(csd.as_ptr(), ALIGN_AVX512);
        let norm = 1.0 / n as f64;
        for i in 0..n {
            csd[i] = fa[i] * fb[i].conj() * norm;
        }
        csd
    }

    fn apply_hann_window(signal: &mut IqBuffer<ALIGN_AVX512>) {
        let n = signal.len();
        if n <= 1 {
            return;
        }
        for i in 0..n {
            let w = 0.5 * (1.0 - (2.0 * PI * i as f64 / (n as f64 - 1.0)).cos());
            signal[i] = signal[i] * w;
        }
    }

    fn fftshift_f64(data: &mut F64Buffer<ALIGN_AVX512>) {
        let n = data.len();
        let mid = n / 2;
        if mid == 0 {
            return;
        }
        for i in 0..mid {
            data.as_mut_slice().swap(i, i + mid);
        }
    }
}

pub struct RfiMitigation;

impl RfiMitigation {
    pub fn median_filter_1d(
        psd: &F64Buffer<ALIGN_AVX512>,
        window_size: usize,
    ) -> F64Buffer<ALIGN_AVX512> {
        assert_aligned(psd.as_ptr(), ALIGN_AVX512);
        let n = psd.len();
        let half = window_size / 2;
        let mut filtered = F64Buffer::<ALIGN_AVX512>::zeros(n);
        assert_aligned(filtered.as_ptr(), ALIGN_AVX512);
        let s = psd.as_slice();

        for i in 0..n {
            let start = i.saturating_sub(half);
            let end = (i + half + 1).min(n);
            let mut window: Vec<f64> = s[start..end].to_vec();
            window.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mid = window.len() / 2;
            filtered[i] = if window.len() % 2 == 0 && window.len() >= 2 {
                (window[mid - 1] + window[mid]) * 0.5
            } else {
                window[mid]
            };
        }

        filtered
    }

    pub fn sigma_clip(
        psd: &F64Buffer<ALIGN_AVX512>,
        sigma: f64,
    ) -> F64Buffer<ALIGN_AVX512> {
        assert_aligned(psd.as_ptr(), ALIGN_AVX512);
        let n = psd.len();
        if n == 0 {
            return F64Buffer::<ALIGN_AVX512>::new();
        }
        let s = psd.as_slice();
        let mean = s.iter().sum::<f64>() / n as f64;
        let variance = s.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
        let std = variance.sqrt();

        let mut cleaned = F64Buffer::<ALIGN_AVX512>::zeros(n);
        assert_aligned(cleaned.as_ptr(), ALIGN_AVX512);
        let threshold = sigma * std;
        for i in 0..n {
            cleaned[i] = if (s[i] - mean).abs() > threshold {
                mean
            } else {
                s[i]
            };
        }

        cleaned
    }

    pub fn hybrid_rfi_clean(
        engine: &mut FourierEngine,
        signal: &IqBuffer<ALIGN_AVX512>,
        med_window: usize,
        sigma: f64,
    ) -> (F64Buffer<ALIGN_AVX512>, F64Buffer<ALIGN_AVX512>) {
        let raw_psd = PowerSpectrumEstimator::periodogram(engine, signal);
        let median = Self::median_filter_1d(&raw_psd, med_window);
        let mut residual = F64Buffer::<ALIGN_AVX512>::zeros(raw_psd.len());
        assert_aligned(residual.as_ptr(), ALIGN_AVX512);
        for i in 0..raw_psd.len() {
            residual[i] = (raw_psd[i] - median[i]).abs();
        }
        let clipped = Self::sigma_clip(&residual, sigma);
        let mut cleaned = F64Buffer::<ALIGN_AVX512>::zeros(raw_psd.len());
        assert_aligned(cleaned.as_ptr(), ALIGN_AVX512);
        for i in 0..raw_psd.len() {
            cleaned[i] = if clipped[i] > 0.0 { median[i] } else { raw_psd[i] };
        }
        (cleaned, raw_psd)
    }
}

pub struct FkTransformer;

impl FkTransformer {
    pub fn transform(
        engine: &mut FourierEngine,
        antenna_matrix: &[IqBuffer<ALIGN_AVX512>],
        n_channels: usize,
        n_samples_per_channel: usize,
    ) -> FkDomain {
        let n_antennas = antenna_matrix.len();
        let freq_fft = n_samples_per_channel.min(2048).next_power_of_two().max(512);
        let k_fft = n_antennas.next_power_of_two().max(16);

        let mut work: Vec<IqBuffer<ALIGN_AVX512>> = Vec::with_capacity(k_fft);
        for ant in antenna_matrix {
            let mut buf = IqBuffer::<ALIGN_AVX512>::with_capacity(freq_fft);
            let take = ant.len().min(freq_fft);
            for i in 0..take {
                buf.push(ant[i]);
            }
            while buf.len() < freq_fft {
                buf.push(Complex64::zero());
            }
            assert_aligned(buf.as_ptr(), ALIGN_AVX512);
            work.push(buf);
        }
        while work.len() < k_fft {
            work.push(IqBuffer::<ALIGN_AVX512>::zeros(freq_fft));
        }

        for row in work.iter_mut() {
            engine.fft_1d(row, true);
        }

        let mut col = IqBuffer::<ALIGN_AVX512>::zeros(k_fft);
        assert_aligned(col.as_ptr(), ALIGN_AVX512);
        for f in 0..freq_fft {
            for k in 0..k_fft {
                col[k] = if k < work.len() && f < work[k].len() {
                    work[k][f]
                } else {
                    Complex64::zero()
                };
            }
            engine.fft_1d(&mut col, true);
            for k in 0..k_fft {
                if k < work.len() && f < work[k].len() {
                    work[k][f] = col[k];
                }
            }
        }

        let mut freqs = F64Buffer::<ALIGN_AVX512>::zeros(freq_fft);
        let mut knums = F64Buffer::<ALIGN_AVX512>::zeros(k_fft);
        assert_aligned(freqs.as_ptr(), ALIGN_AVX512);
        assert_aligned(knums.as_ptr(), ALIGN_AVX512);
        for i in 0..freq_fft {
            let shifted = if i < freq_fft / 2 { i + freq_fft / 2 } else { i - freq_fft / 2 };
            freqs[shifted] = (i as f64 / freq_fft as f64) - 0.5;
        }
        for i in 0..k_fft {
            let shifted = if i < k_fft / 2 { i + k_fft / 2 } else { i - k_fft / 2 };
            knums[shifted] = (i as f64 / k_fft as f64) - 0.5;
        }

        FkDomain {
            data: work,
            n_channels: n_channels,
            n_freq_bins: freq_fft,
            frequency_axis_hz: freqs,
            wavenumber_axis: knums,
        }
    }
}

pub struct TerminalSpectrumDisplay;

impl TerminalSpectrumDisplay {
    pub fn render_histogram(
        psd: &F64Buffer<ALIGN_AVX512>,
        title: &str,
        db_scale: bool,
        n_bars: usize,
        height: usize,
    ) -> String {
        assert_aligned(psd.as_ptr(), ALIGN_AVX512);
        let n = psd.len();
        if n == 0 {
            return format!("{} (no data)\n", title);
        }
        let s = psd.as_slice();

        let bin_size = (n / n_bars).max(1);
        let n_effective_bins = (n / bin_size).min(n_bars);
        let mut binned = vec![0.0f64; n_effective_bins];

        for (bi, chunk) in s.chunks(bin_size).take(n_effective_bins).enumerate() {
            binned[bi] = chunk.iter().sum::<f64>() / chunk.len() as f64;
        }

        let (display, max_v, min_v) = if db_scale {
            let mut db: Vec<f64> = binned.iter().map(|v| 10.0 * v.max(1e-30).log10()).collect();
            let min_v = db.iter().cloned().fold(f64::INFINITY, f64::min);
            let max_v = db.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            (db, max_v, min_v)
        } else {
            let min_v = binned.iter().cloned().fold(f64::INFINITY, f64::min);
            let max_v = binned.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            (binned, max_v, min_v)
        };

        let unit = if db_scale { "dB" } else { "power" };
        let mut out = String::new();
        out.push_str(&format!(
            "\n  ╔══════════════════════════════════════════════════════════════════════════════════╗\n"
        ));
        out.push_str(&format!(
            "  ║  {:^76}  ║\n", title
        ));
        out.push_str(&format!(
            "  ║  {units:^76}  ║\n",
            units = format!(
                "Max = {:.3} {}   Min = {:.3} {}   Bins = {}",
                max_v, unit, min_v, unit, n_effective_bins
            )
        ));
        out.push_str(&format!(
            "  ╠══════════════════════════════════════════════════════════════════════════════════╣\n"
        ));

        let bars = [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

        let range = (max_v - min_v).max(1e-10);

        let mut lines: Vec<Vec<char>> = (0..height)
            .map(|_| vec![' '; n_effective_bins])
            .collect();

        for (i, &v) in display.iter().enumerate() {
            let norm = ((v - min_v) / range * (height * 8) as f64).round() as usize;
            let full_blocks = norm / 8;
            let partial = norm % 8;

            for row in 0..full_blocks.min(height) {
                let r = height - 1 - row;
                if r < lines.len() && i < lines[r].len() {
                    lines[r][i] = '█';
                }
            }
            if full_blocks < height {
                let r = height - 1 - full_blocks;
                if r < lines.len() && i < lines[r].len() && partial > 0 {
                    lines[r][i] = bars[partial.min(7)];
                }
            }
        }

        let scale_marks = [
            ("max", height - 1),
            ("",    height / 2),
            ("min", 0),
        ];
        for (row_idx, line) in lines.iter().enumerate() {
            let label = scale_marks.iter()
                .find(|(_, r)| *r == row_idx)
                .map(|(s, _)| *s)
                .unwrap_or("");
            let value_label = if row_idx == height - 1 {
                format!("{:>8.2} ", max_v)
            } else if row_idx == height / 2 {
                format!("{:>8.2} ", (max_v + min_v) / 2.0)
            } else if row_idx == 0 {
                format!("{:>8.2} ", min_v)
            } else {
                format!("{:>8} ", label)
            };
            out.push_str(&format!(
                "  ║ {}│{}│ ║\n",
                value_label,
                line.iter().collect::<String>()
            ));
        }

        out.push_str(&format!(
            "  ║ {dash:>9}└{dash_bars:─<width$}┘ ║\n",
            dash = "",
            dash_bars = "",
            width = n_effective_bins
        ));
        let axis_label = if n_effective_bins >= 4 {
            format!(
                "{:>9}  {:<left$}center{:>right$}",
                "freq",
                "-Nyq",
                "+Nyq",
                left = n_effective_bins / 2 - 3,
                right = n_effective_bins / 2 - 4
            )
        } else {
            String::new()
        };
        out.push_str(&format!("  ╚══════════════════════════════════════════════════════════════════════════════════╝\n"));
        let _ = axis_label;
        out
    }

    pub fn render_pulsar_profile(
        profile: &F64Buffer<ALIGN_AVX512>,
        title: &str,
        pulse_phase: f64,
    ) -> String {
        Self::render_histogram(profile, title, false, 64, 16)
    }

    pub fn render_spectral_line(
        psd: &F64Buffer<ALIGN_AVX512>,
        center_freq_hz: f64,
        bandwidth_hz: f64,
        title: &str,
    ) -> String {
        let n = psd.len();
        let mut out = Self::render_histogram(psd, title, true, 64, 18);
        out.push_str(&format!(
            "    Center = {:.3} GHz    Bandwidth = {:.3} MHz    Bins = {}\n",
            center_freq_hz / 1e9,
            bandwidth_hz / 1e6,
            n
        ));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_tone(freq: f64, fs: f64, n: usize, noise: f64) -> IqBuffer<ALIGN_AVX512> {
        let mut sig = IqBuffer::<ALIGN_AVX512>::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / fs;
            let phase = 2.0 * PI * freq * t;
            sig.push(Complex64::new(
                phase.cos() + noise * (i as f64 * 0.037).sin() * 0.5,
                phase.sin() + noise * (i as f64 * 0.053).cos() * 0.5,
            ));
        }
        sig
    }

    #[test]
    fn test_fft_roundtrip() {
        let mut engine = FourierEngine::new();
        let n = 64;
        let mut sig = IqBuffer::<ALIGN_AVX512>::with_capacity(n);
        for i in 0..n {
            sig.push(Complex64::new(i as f64, (i * 2) as f64));
        }
        let original = sig.clone();
        engine.fft_1d(&mut sig, true);
        engine.fft_1d(&mut sig, false);
        for i in 0..n {
            assert!((sig[i] - original[i]).norm() < 1e-8);
        }
    }

    #[test]
    fn test_periodogram_finds_tone() {
        let mut engine = FourierEngine::new();
        let fs = 1e6;
        let freq = 100_000.0;
        let sig = make_tone(freq, fs, 2048, 0.0);
        let psd = PowerSpectrumEstimator::periodogram(&mut engine, &sig);
        let peak_idx = psd.as_slice().iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap().0;
        let n = psd.len();
        let peak_freq = (peak_idx as f64 / n as f64 - 0.5).abs() * fs;
        assert!((peak_freq - freq).abs() / fs < 0.05);
    }

    #[test]
    fn test_median_filter() {
        let n = 32;
        let mut data = F64Buffer::<ALIGN_AVX512>::zeros(n);
        for i in 0..n {
            data[i] = (i as f64 / n as f64).sin() * 10.0 + 5.0;
        }
        data[5] = 1000.0;
        data[20] = 999.0;

        let cleaned = RfiMitigation::median_filter_1d(&data, 7);
        assert!(cleaned[5] < 100.0);
        assert!(cleaned[20] < 100.0);
    }

    #[test]
    fn test_fk_domain() {
        let mut engine = FourierEngine::new();
        let n_ant = 8;
        let n_sam = 32;
        let mut matrix: Vec<IqBuffer<ALIGN_AVX512>> = Vec::with_capacity(n_ant);
        for a in 0..n_ant {
            let mut buf = IqBuffer::<ALIGN_AVX512>::with_capacity(n_sam);
            for s in 0..n_sam {
                buf.push(Complex64::new(
                    (s as f64 * 0.3 + a as f64 * 0.1).cos(),
                    (s as f64 * 0.3 + a as f64 * 0.1).sin(),
                ));
            }
            matrix.push(buf);
        }
        let fk = FkTransformer::transform(&mut engine, &matrix, n_ant, n_sam);
        assert!(fk.n_freq_bins.is_power_of_two());
        assert!(!fk.data.is_empty());
    }

    #[test]
    fn test_ascii_display_nonempty() {
        let n = 256;
        let mut psd = F64Buffer::<ALIGN_AVX512>::zeros(n);
        for i in 0..n {
            psd[i] = (i as f64 * 0.05).sin().powi(2) + 0.1;
        }
        let output = TerminalSpectrumDisplay::render_histogram(
            &psd, "TEST SPECTRUM", true, 64, 12
        );
        assert!(output.contains("TEST SPECTRUM"));
        assert!(output.contains('█'));
    }
}
