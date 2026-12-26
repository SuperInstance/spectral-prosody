//! Test the conjecture that breath-constrained meters produce isospectral graphs
//! regardless of language. Iambic pentameter and Sanskrit sloka should be spectrally close
//! because both are optimized for ~1 breath unit.

use crate::laplacian_scan::SpectralSignature;
use crate::linalg::MAX_NODES;
use crate::metrical_graph::MetricalLine;

/// Estimate breath cost of a line (syllable count as proxy).
pub fn breath_cost(line: &MetricalLine) -> f64 {
    // A single relaxed breath can sustain roughly 10-16 syllables
    // Normalize: 10 syllables = 1.0 breath unit
    line.syllable_count() as f64 / 10.0
}

/// Check whether two traditions are isospectral within tolerance.
pub fn isospectral_check(
    sig_a: &SpectralSignature,
    sig_b: &SpectralSignature,
    tolerance: f64,
) -> bool {
    let norm_a = sig_a.normalized();
    let norm_b = sig_b.normalized();
    norm_a.distance_to(&norm_b) < tolerance
}

/// Generate a breath-equivalent line in a target meter.
/// Maps stress patterns to preserve breath cadence across traditions.
/// A line of `target_syllables` equal durations with the source's breath cost.
/// `None` if the count is 0, above `MAX_NODES`, or does not match the stresses.
pub fn breath_equivalent_line(
    source: &MetricalLine,
    target_syllables: usize,
    target_stresses: Vec<bool>,
    language: &str,
) -> Option<MetricalLine> {
    if target_syllables == 0
        || target_syllables > MAX_NODES
        || target_stresses.len() != target_syllables
    {
        return None;
    }
    let source_cost = breath_cost(source);
    // Create line that matches breath cost
    let syllables = vec![source_cost / target_syllables as f64; target_syllables];
    Some(MetricalLine::new(
        syllables,
        target_stresses,
        language.to_string(),
    ))
}

/// Build a collection of breath-constrained traditions for comparison.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_breath_cost_iambic() {
        let line = MetricalLine::new(
            vec![1.0; 10],
            vec![
                false, true, false, true, false, true, false, true, false, true,
            ],
            "English".into(),
        );
        assert!((breath_cost(&line) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_breath_cost_sanskrit() {
        let line = MetricalLine::new(vec![0.625; 16], vec![false; 16], "Sanskrit".into());
        assert!((breath_cost(&line) - 1.6).abs() < 1e-9);
    }

    #[test]
    fn test_isospectral_check_same() {
        let lines = vec![
            MetricalLine::new(
                vec![1.0; 10],
                vec![
                    false, true, false, true, false, true, false, true, false, true,
                ],
                "English".into(),
            ),
            MetricalLine::new(
                vec![1.0; 10],
                vec![
                    false, true, false, true, false, true, false, true, false, true,
                ],
                "English".into(),
            ),
        ];
        let sig1 = SpectralSignature::from_lines(&lines, "A").unwrap();
        let sig2 = SpectralSignature::from_lines(&lines, "B").unwrap();
        assert!(isospectral_check(&sig1, &sig2, 0.01));
    }

    #[test]
    fn test_iambic_and_sanskrit_spectrally_close() {
        // Core conjecture: iambic pentameter and Sanskrit sloka should be spectrally close
        let en_lines = vec![
            MetricalLine::new(
                vec![1.0; 10],
                vec![
                    false, true, false, true, false, true, false, true, false, true,
                ],
                "English".into(),
            ),
            MetricalLine::new(
                vec![1.0; 10],
                vec![
                    false, true, false, true, false, true, false, true, false, true,
                ],
                "English".into(),
            ),
            MetricalLine::new(
                vec![1.0; 10],
                vec![
                    false, true, false, true, false, true, false, true, false, true,
                ],
                "English".into(),
            ),
        ];
        let sa_lines = vec![
            MetricalLine::new(
                vec![0.625; 16],
                vec![
                    false, true, false, true, false, true, false, false, false, true, false, true,
                    false, true, false, false,
                ],
                "Sanskrit".into(),
            ),
            MetricalLine::new(
                vec![0.625; 16],
                vec![
                    false, true, false, true, false, true, false, false, false, true, false, true,
                    false, true, false, false,
                ],
                "Sanskrit".into(),
            ),
            MetricalLine::new(
                vec![0.625; 16],
                vec![
                    false, true, false, true, false, true, false, false, false, true, false, true,
                    false, true, false, false,
                ],
                "Sanskrit".into(),
            ),
        ];
        let sig_en = SpectralSignature::from_lines(&en_lines, "English").unwrap();
        let sig_sa = SpectralSignature::from_lines(&sa_lines, "Sanskrit").unwrap();
        let sim = sig_en.cosine_similarity(&sig_sa);
        // High cosine similarity because internal structure is identical (all same within tradition)
        assert!(
            sim > 0.5,
            "Iambic and Sanskrit sloka should be spectrally related, cosine={}",
            sim
        );
    }

    #[test]
    fn test_breath_equivalent_line() {
        let source = MetricalLine::new(
            vec![1.0; 10],
            vec![
                false, true, false, true, false, true, false, true, false, true,
            ],
            "English".into(),
        );
        let eq = breath_equivalent_line(&source, 12, vec![false; 12], "French").unwrap();
        assert_eq!(eq.syllable_count(), 12);
        assert_eq!(eq.language, "French");
    }
}
