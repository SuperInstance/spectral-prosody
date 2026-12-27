use crate::error::ProsodyError;
use crate::linalg::symmetric_eigen;
use crate::prosody::ProsodyGraph;

/// A single rhythmic layer extracted from the graph Laplacian spectrum.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RhythmLayer {
    pub eigenvalue: f64,
    pub eigenvector: Vec<f64>,
    pub period: f64,
    pub strength: f64,
}

/// Extracts rhythmic layers via spectral decomposition of the graph Laplacian.
pub struct RhythmExtractor {
    /// Maximum number of layers to extract.
    pub max_layers: usize,
}

impl Default for RhythmExtractor {
    fn default() -> Self {
        Self { max_layers: 10 }
    }
}

impl RhythmExtractor {
    pub fn new(max_layers: usize) -> Self {
        Self { max_layers }
    }

    /// The `max_layers` smallest eigenpairs of the graph Laplacian, ascending.
    ///
    /// Low eigenvalues → macro rhythm (slow variation over the sequence).
    /// Higher eigenvalues → finer variation. `period` is 2π/√λ, a relative
    /// scale and not a measured time, and is capped at four times the span.
    pub fn extract(&self, graph: &ProsodyGraph) -> Result<Vec<RhythmLayer>, ProsodyError> {
        graph.check()?;
        let (values, vectors) = symmetric_eigen(&graph.laplacian).ok_or_else(|| {
            ProsodyError::DecompositionFailed(
                "Laplacian is not symmetric, or no convergence".into(),
            )
        })?;
        let times = graph.nodes.iter().map(|n| n.time);
        let span =
            times.clone().fold(f64::NEG_INFINITY, f64::max) - times.fold(f64::INFINITY, f64::min);

        Ok(values
            .into_iter()
            .zip(vectors)
            .take(self.max_layers)
            .map(|(value, eigenvector)| {
                // Rounding can put a zero eigenvalue a little below zero.
                let eigenvalue = value.max(0.0);
                let period = if eigenvalue > 1e-12 {
                    (std::f64::consts::TAU / eigenvalue.sqrt()).min(span * 4.0)
                } else {
                    span * 4.0
                };
                RhythmLayer {
                    eigenvalue,
                    eigenvector,
                    period,
                    strength: 1.0 / (1.0 + eigenvalue),
                }
            })
            .collect())
    }
}

/// Compute the algebraic connectivity (Fiedler value) — the second smallest eigenvalue.
pub fn algebraic_connectivity(graph: &ProsodyGraph) -> Result<f64, ProsodyError> {
    let layers = RhythmExtractor::new(2).extract(graph)?;
    Ok(layers[1].eigenvalue)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prosody::ProsodyNode;

    fn make_graph(n: usize, sigma: f64) -> ProsodyGraph {
        let nodes: Vec<ProsodyNode> = (0..n)
            .map(|i| ProsodyNode::new(i as f64 * 0.5, 1.0, 220.0, 0.25, 3000.0))
            .collect();
        ProsodyGraph::build_full(nodes, sigma).unwrap()
    }

    #[test]
    fn test_extract_basic() {
        let graph = make_graph(10, 1.0);
        let extractor = RhythmExtractor::new(5);
        let layers = extractor.extract(&graph).unwrap();
        assert!(!layers.is_empty());
        assert!(layers.len() <= 5);
    }

    #[test]
    fn test_layers_sorted_by_eigenvalue() {
        let graph = make_graph(8, 0.5);
        let extractor = RhythmExtractor::new(4);
        let layers = extractor.extract(&graph).unwrap();
        for w in layers.windows(2) {
            assert!(w[0].eigenvalue <= w[1].eigenvalue + 1e-6);
        }
    }

    #[test]
    fn test_eigenvector_norm() {
        let graph = make_graph(6, 1.0);
        let extractor = RhythmExtractor::new(3);
        let layers = extractor.extract(&graph).unwrap();
        for layer in &layers {
            let norm: f64 = layer.eigenvector.iter().map(|x| x * x).sum::<f64>().sqrt();
            assert!((norm - 1.0).abs() < 1e-6, "norm = {norm}");
        }
    }

    #[test]
    fn test_period_and_strength() {
        let graph = make_graph(10, 1.0);
        let extractor = RhythmExtractor::new(3);
        let layers = extractor.extract(&graph).unwrap();
        for layer in &layers {
            assert!(layer.period > 0.0);
            assert!(layer.strength > 0.0);
            assert!(layer.strength <= 1.0);
        }
    }

    #[test]
    fn test_algebraic_connectivity() {
        let graph = make_graph(8, 1.0);
        let ac = algebraic_connectivity(&graph).unwrap();
        assert!(ac >= 0.0);
    }

    #[test]
    fn test_too_few_nodes() {
        let nodes = vec![ProsodyNode::new(0.0, 1.0, 220.0, 0.25, 3000.0)];
        let graph = ProsodyGraph {
            nodes,
            edges: vec![vec![0.0]],
            laplacian: vec![vec![0.0]],
        };
        let extractor = RhythmExtractor::new(5);
        assert!(extractor.extract(&graph).is_err());
    }

    #[test]
    fn test_eigenvalue_nonnegative() {
        let graph = make_graph(12, 0.8);
        let extractor = RhythmExtractor::new(6);
        let layers = extractor.extract(&graph).unwrap();
        for layer in &layers {
            assert!(layer.eigenvalue >= 0.0);
        }
    }

    #[test]
    fn test_extract_two_cluster_rhythm() {
        // Two clusters of nodes far apart → should show up in spectral structure
        let mut nodes = Vec::new();
        for i in 0..5 {
            nodes.push(ProsodyNode::new(i as f64 * 0.3, 1.0, 220.0, 0.15, 3000.0));
        }
        for i in 0..5 {
            nodes.push(ProsodyNode::new(
                10.0 + i as f64 * 0.3,
                1.0,
                220.0,
                0.15,
                3000.0,
            ));
        }
        let graph = ProsodyGraph::build_full(nodes, 1.0).unwrap();
        let extractor = RhythmExtractor::new(5);
        let layers = extractor.extract(&graph).unwrap();
        assert!(layers.len() >= 2);
        // First eigenvalue should be very small (nearly disconnected)
        assert!(layers[0].eigenvalue < 1.0);
    }
}
