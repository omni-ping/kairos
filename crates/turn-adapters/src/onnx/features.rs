//! Whisper Tiny features for an eight-second, left-padded Smart Turn input.
use std::f32::consts::TAU;

type Complex = (f32, f32);

// Mixed-radix FFT. The 400-point window factors into 2s and 5s.
// Reuse the two buffers at each recursion depth.
fn fft(data: &mut [Complex], scratch: &mut [Complex], roots: &[Complex]) {
    let n = data.len();
    if n == 1 {
        return;
    }
    let radix = if n.is_multiple_of(2) { 2 } else { 5 };
    let m = n / radix;
    for j in 0..radix {
        let part = &mut scratch[j * m..(j + 1) * m];
        for k in 0..m {
            part[k] = data[k * radix + j]
        }
    }
    for part in scratch.chunks_exact_mut(m) {
        fft(part, &mut data[..m], roots)
    }
    for (k, result) in data.iter_mut().enumerate() {
        let mut sum = (0., 0.);
        for j in 0..radix {
            let (x, y) = scratch[j * m + k % m];
            let (c, s) = roots[(k * j % n) * (400 / n)];
            sum.0 += x * c - y * s;
            sum.1 += x * s + y * c;
        }
        *result = sum;
    }
}

// Slaney scale is linear to 1 kHz and logarithmic above that.
fn filters() -> Vec<Vec<(usize, f32)>> {
    let step = 6.4f32.ln() / 27.;
    let max = 15. + 8f32.ln() / step;
    let edges: Vec<_> = (0u16..82)
        .map(|i| {
            let mel = f32::from(i) * max / 81.;
            if mel < 15. {
                mel * 1000. / 15.
            } else {
                1000. * ((mel - 15.) * step).exp()
            }
        })
        .collect();
    edges
        .windows(3)
        .map(|e| {
            (0u16..201)
                .filter_map(|k| {
                    let f = 40. * f32::from(k);
                    let weight = ((f - e[0]) / (e[1] - e[0])).min((e[2] - f) / (e[2] - e[1]));
                    (weight > 0.).then_some((usize::from(k), weight * 2. / (e[2] - e[0])))
                })
                .collect()
        })
        .collect()
}

pub(super) fn log_mel(pcm: &[i16]) -> Vec<f32> {
    const N: usize = 128000;
    let tail = &pcm[pcm.len().saturating_sub(N)..];
    let mut x = vec![0.; N];
    for (v, &s) in x[N - tail.len()..].iter_mut().zip(tail) {
        *v = f32::from(s) / 32768.
    }
    let mean = x.iter().sum::<f32>() / 128000.;
    let variance = x.iter().map(|a| (a - mean).powi(2)).sum::<f32>() / 128000.;
    // RMS² = variance + mean². Keep normal speech normalization unchanged.
    let std = if variance + mean * mean < 1e-6 {
        1e-3
    } else {
        (variance + 1e-7).sqrt()
    };
    for v in &mut x {
        *v = (*v - mean) / std
    }
    let roots: Vec<_> = (0u16..400)
        .map(|i| {
            let (s, c) = (-TAU * f32::from(i) / 400.).sin_cos();
            (c, s)
        })
        .collect();
    let filters = filters();
    let mut features = vec![0.; 80 * 800];
    let mut spectrum = [(0., 0.); 400];
    let mut scratch = spectrum;
    for t in 0usize..800 {
        for k in 0..400 {
            // Centered STFT with reflection padding and periodic Hann window.
            let index = (160 * t + k).abs_diff(200);
            let index = if index >= N { 2 * N - 2 - index } else { index };
            spectrum[k] = (x[index] * (0.5 - 0.5 * roots[k].0), 0.);
        }
        fft(&mut spectrum, &mut scratch, &roots);
        for (m, filter) in filters.iter().enumerate() {
            let power = filter
                .iter()
                .map(|&(k, w)| {
                    let (a, b) = spectrum[k];
                    w * (a * a + b * b)
                })
                .sum::<f32>();
            features[m * 800 + t] = power.max(1e-10).log10();
        }
    }
    let floor = features.iter().copied().fold(f32::NEG_INFINITY, f32::max) - 8.;
    for v in &mut features {
        *v = (v.max(floor) + 4.) / 4.
    }
    features
}

#[test]
fn hiss_stays_below_normal_speech_energy() {
    let peak = |amp: i16| {
        log_mel(&[amp, amp, -amp, -amp].repeat(32000))
            .into_iter()
            .fold(f32::NEG_INFINITY, f32::max)
    };
    assert!(peak(16) + 0.12 < peak(1600));
}
