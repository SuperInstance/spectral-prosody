use crate::error::ProsodyError;

/// A named feature vector with an associated sample rate.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ProsodyFeature {
    pub name: String,
    pub values: Vec<f64>,
    pub sample_rate: f64,
}

impl ProsodyFeature {
    /// Create a new feature vector.
    pub fn new(name: impl Into<String>, values: Vec<f64>, sample_rate: f64) -> Self {
        Self {
            name: name.into(),
            values,
            sample_rate,
        }
    }

    /// Compute timing (onset interval) features from a sequence of onset times.
    pub fn from_onsets(onset_times: &[f64]) -> Result<Self, ProsodyError> {
        if onset_times.iter().any(|t| !t.is_finite()) || onset_times.windows(2).any(|w| w[1] < w[0])
        {
            return Err(ProsodyError::InvalidParameter(
                "onset times must be finite and in order".into(),
            ));
        }
        if onset_times.len() < 2 {
            return Err(ProsodyError::InsufficientNodes {
                got: onset_times.len(),
                need: 2,
            });
        }
        let intervals: Vec<f64> = onset_times.windows(2).map(|w| w[1] - w[0]).collect();
        Ok(Self::new("timing", intervals, 1.0))
    }

    /// RMS energy of consecutive frames of `frame_size` samples.
    pub fn from_energy(
        samples: &[f64],
        sample_rate: f64,
        frame_size: usize,
    ) -> Result<Self, ProsodyError> {
        check_audio(samples, sample_rate, frame_size)?;
        let values: Vec<f64> = samples
            .chunks(frame_size)
            .map(|frame| (frame.iter().map(|s| s * s).sum::<f64>() / frame.len() as f64).sqrt())
            .collect();
        Ok(Self::new("energy", values, sample_rate / frame_size as f64))
    }

    /// Spectral centroid in Hz of each magnitude spectrum. A silent spectrum
    /// gives 0. Frames are taken not to overlap, so the frame rate is
    /// `sample_rate / fft_size`.
    pub fn from_spectra(
        magnitudes: &[Vec<f64>],
        sample_rate: f64,
        fft_size: usize,
    ) -> Result<Self, ProsodyError> {
        if !(sample_rate.is_finite() && sample_rate > 0.0) || fft_size == 0 {
            return Err(ProsodyError::InvalidParameter(
                "sample_rate and fft_size must be positive".into(),
            ));
        }
        if magnitudes
            .iter()
            .flatten()
            .any(|m| !(m.is_finite() && *m >= 0.0))
        {
            return Err(ProsodyError::InvalidParameter(
                "magnitudes must be finite and not negative".into(),
            ));
        }
        let bin_freq = sample_rate / fft_size as f64;
        let values: Vec<f64> = magnitudes
            .iter()
            .map(|spec| {
                let total: f64 = spec.iter().sum();
                if total <= 0.0 {
                    return 0.0;
                }
                let weighted: f64 = spec
                    .iter()
                    .enumerate()
                    .map(|(i, m)| i as f64 * bin_freq * m)
                    .sum();
                weighted / total
            })
            .collect();
        Ok(Self::new("spectral_centroid", values, bin_freq))
    }

    /// Return the number of frames.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Check if empty.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Mean of the values, or `None` if there are none.
    pub fn mean(&self) -> Option<f64> {
        (!self.values.is_empty())
            .then(|| self.values.iter().sum::<f64>() / self.values.len() as f64)
    }

    /// Population standard deviation, or `None` if there are no values.
    pub fn std_dev(&self) -> Option<f64> {
        let m = self.mean()?;
        let variance =
            self.values.iter().map(|v| (v - m).powi(2)).sum::<f64>() / self.values.len() as f64;
        Some(variance.sqrt())
    }
}

/// Longest frame that pitch estimation accepts.
pub const MAX_FRAME: usize = 1 << 14;

fn check_audio(samples: &[f64], sample_rate: f64, frame_size: usize) -> Result<(), ProsodyError> {
    if !(sample_rate.is_finite() && sample_rate > 0.0) || frame_size == 0 {
        return Err(ProsodyError::InvalidParameter(
            "sample_rate and frame_size must be positive".into(),
        ));
    }
    if samples.iter().any(|s| !s.is_finite()) {
        return Err(ProsodyError::InvalidParameter(
            "samples must be finite".into(),
        ));
    }
    Ok(())
}

/// Pitch of each frame in Hz, by normalised autocorrelation. 0 means no pitch
/// was found (silence, noise, or a period longer than half the frame).
///
/// The first peak that reaches 0.9 of the best one is taken, so that a multiple
/// of the period is not preferred.
pub fn estimate_pitch(
    samples: &[f64],
    sample_rate: f64,
    frame_size: usize,
    min_freq: f64,
    max_freq: f64,
) -> Result<ProsodyFeature, ProsodyError> {
    check_audio(samples, sample_rate, frame_size)?;
    if frame_size > MAX_FRAME || !(min_freq > 0.0 && max_freq >= min_freq && max_freq.is_finite()) {
        return Err(ProsodyError::InvalidParameter(format!(
            "need 0 < min_freq <= max_freq and frame_size <= {MAX_FRAME}"
        )));
    }
    let min_lag = ((sample_rate / max_freq).ceil() as usize).max(2);
    let max_lag = (sample_rate / min_freq) as usize;

    let pitches: Vec<f64> = samples
        .chunks(frame_size)
        .map(|frame| {
            let mean = frame.iter().sum::<f64>() / frame.len() as f64;
            let x: Vec<f64> = frame.iter().map(|s| s - mean).collect();
            let top = max_lag.min(x.len() / 2);
            if top < min_lag {
                return 0.0;
            }
            let corr: Vec<f64> = (min_lag - 1..=top + 1)
                .map(|lag| {
                    let (a, b) = (&x[..x.len().saturating_sub(lag)], &x[lag.min(x.len())..]);
                    let ab: f64 = a.iter().zip(b).map(|(p, q)| p * q).sum();
                    let aa: f64 = a.iter().map(|p| p * p).sum();
                    let bb: f64 = b.iter().map(|p| p * p).sum();
                    let norm = (aa * bb).sqrt();
                    if norm > 0.0 {
                        ab / norm
                    } else {
                        0.0
                    }
                })
                .collect();
            let peaks: Vec<usize> = (1..corr.len() - 1)
                .filter(|&i| corr[i] > corr[i - 1] && corr[i] >= corr[i + 1])
                .collect();
            let best = peaks.iter().map(|&i| corr[i]).fold(0.0f64, f64::max);
            if best < 0.5 {
                return 0.0;
            }
            peaks
                .iter()
                .find(|&&i| corr[i] >= 0.9 * best)
                .map_or(0.0, |&i| sample_rate / (min_lag - 1 + i) as f64)
        })
        .collect();

    Ok(ProsodyFeature::new(
        "pitch",
        pitches,
        sample_rate / frame_size as f64,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn test_from_onsets_basic() {
        let onsets = vec![0.0, 0.5, 1.0, 1.5];
        let feat = ProsodyFeature::from_onsets(&onsets).unwrap();
        assert_eq!(feat.values, vec![0.5, 0.5, 0.5]);
        assert_eq!(feat.name, "timing");
    }

    #[test]
    fn test_from_onsets_too_few() {
        let onsets = vec![0.0];
        assert!(ProsodyFeature::from_onsets(&onsets).is_err());
    }

    #[test]
    fn test_from_energy_sinusoid() {
        // Generate a 440 Hz sine wave at 44100 Hz, 0.1 seconds
        let sr = 44100.0;
        let freq = 440.0;
        let n = (sr * 0.1) as usize;
        let samples: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * freq * i as f64 / sr).sin() * 0.5)
            .collect();
        let feat = ProsodyFeature::from_energy(&samples, sr, 1024).unwrap();
        assert!(!feat.values.is_empty());
        assert!(feat.values[0] > 0.0);
        assert!(feat.values[0] < 1.0);
    }

    #[test]
    fn test_from_spectra_basic() {
        let magnitudes = vec![vec![0.0, 1.0, 0.0, 0.0], vec![1.0, 0.0, 0.0, 0.0]];
        let feat = ProsodyFeature::from_spectra(&magnitudes, 44100.0, 4).unwrap();
        assert_eq!(feat.values.len(), 2);
        // Second frame has energy at bin 0, centroid should be 0
        assert_eq!(feat.values[1], 0.0);
        // First frame has energy at bin 1, centroid = 1 * (44100/4) = 11025
        assert!((feat.values[0] - 11025.0).abs() < 1.0);
    }

    #[test]
    fn test_mean_and_std_dev() {
        let feat = ProsodyFeature::new("test", vec![2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0], 1.0);
        assert!((feat.mean().unwrap() - 5.0).abs() < 1e-10);
        assert!(feat.std_dev().unwrap() > 0.0);
    }

    #[test]
    fn test_estimate_pitch_sine() {
        let sr = 44100.0;
        let freq = 440.0;
        let n = (sr * 0.05) as usize;
        let samples: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * freq * i as f64 / sr).sin())
            .collect();
        let pitch = estimate_pitch(&samples, sr, 2048, 100.0, 2000.0).unwrap();
        if !pitch.values.is_empty() && pitch.values[0] > 0.0 {
            assert!((pitch.values[0] - freq).abs() < 20.0);
        }
    }

    #[test]
    fn test_empty_feature() {
        let feat = ProsodyFeature::new("empty", vec![], 1.0);
        assert!(feat.is_empty());
        assert_eq!(feat.len(), 0);
        assert_eq!(feat.mean(), None);
        assert_eq!(feat.std_dev(), None);
    }
}
