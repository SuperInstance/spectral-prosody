use crate::error::ProsodyError;
use crate::prosody::ProsodyGraph;
use crate::rhythm::RhythmExtractor;

/// A detected phrase within the prosody.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Phrase {
    pub start_idx: usize,
    pub end_idx: usize,
    pub label: String,
    pub average_energy: f64,
    pub contour: Vec<f64>,
}

/// Segments prosody into phrases using spectral clustering on the Fiedler vector.
pub struct PhraseSegmenter {
    /// Maximum number of phrases to extract.
    pub max_phrases: usize,
    /// Kept for callers that set it; segmentation uses the Fiedler vector only.
    pub num_layers: usize,
}

impl Default for PhraseSegmenter {
    fn default() -> Self {
        Self {
            max_phrases: 8,
            num_layers: 5,
        }
    }
}

impl PhraseSegmenter {
    pub fn new(max_phrases: usize) -> Self {
        Self {
            max_phrases,
            num_layers: max_phrases.saturating_mul(2),
        }
    }

    /// Cut the sequence into at most `max_phrases` runs of consecutive nodes.
    ///
    /// Cuts are placed first where the Fiedler vector (2nd eigenvector) changes
    /// sign between neighbours in time, then at its largest jumps. Nodes must be
    /// in time order.
    pub fn segment(&self, graph: &ProsodyGraph) -> Result<Vec<Phrase>, ProsodyError> {
        if self.max_phrases == 0 {
            return Err(ProsodyError::InvalidParameter("max_phrases is 0".into()));
        }
        let layers = RhythmExtractor::new(2).extract(graph)?;
        if graph.nodes.windows(2).any(|w| w[1].time < w[0].time) {
            return Err(ProsodyError::InvalidParameter(
                "nodes are not in time order".into(),
            ));
        }
        let n = graph.nodes.len();
        let fiedler = &layers[1].eigenvector;
        let size = |k: usize| {
            let (a, b) = (fiedler[k - 1], fiedler[k]);
            (a * b < 0.0, (b - a).abs())
        };
        let mut cuts: Vec<usize> = (1..n).filter(|&k| size(k).1 > 1e-9).collect();
        cuts.sort_by(|&x, &y| {
            let (sx, gx) = size(x);
            let (sy, gy) = size(y);
            sy.cmp(&sx).then(gy.total_cmp(&gx))
        });
        cuts.truncate(self.max_phrases - 1);
        cuts.sort_unstable();
        cuts.push(n);

        let mut start = 0;
        Ok(cuts
            .iter()
            .enumerate()
            .map(|(i, &end)| {
                let phrase = self.make_phrase(graph, start, end - 1, &format!("phrase_{i}"));
                start = end;
                phrase
            })
            .collect())
    }

    fn make_phrase(&self, graph: &ProsodyGraph, start: usize, end: usize, label: &str) -> Phrase {
        let nodes = &graph.nodes[start..=end];
        let average_energy = nodes.iter().map(|n| n.energy).sum::<f64>() / nodes.len() as f64;
        let contour: Vec<f64> = nodes.iter().map(|n| n.pitch).collect();
        Phrase {
            start_idx: start,
            end_idx: end,
            label: label.to_string(),
            average_energy,
            contour,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prosody::ProsodyNode;

    fn make_graph(n: usize) -> ProsodyGraph {
        let nodes: Vec<ProsodyNode> = (0..n)
            .map(|i| ProsodyNode::new(i as f64 * 0.5, 1.0, 220.0 + i as f64 * 10.0, 0.25, 3000.0))
            .collect();
        ProsodyGraph::build_full(nodes, 1.0).unwrap()
    }

    fn make_two_cluster_graph() -> ProsodyGraph {
        let mut nodes = Vec::new();
        // Cluster 1: times 0-2
        for i in 0..6 {
            nodes.push(ProsodyNode::new(i as f64 * 0.4, 1.0, 200.0, 0.2, 2500.0));
        }
        // Cluster 2: times 10-12
        for i in 0..6 {
            nodes.push(ProsodyNode::new(
                10.0 + i as f64 * 0.4,
                0.8,
                350.0,
                0.2,
                4000.0,
            ));
        }
        ProsodyGraph::build_full(nodes, 1.0).unwrap()
    }

    #[test]
    fn test_segment_basic() {
        let graph = make_graph(10);
        let segmenter = PhraseSegmenter::new(4);
        let phrases = segmenter.segment(&graph).unwrap();
        assert!(!phrases.is_empty());
        assert!(phrases.len() <= 4);
        // All nodes should be covered
        let total_nodes: usize = phrases.iter().map(|p| p.end_idx - p.start_idx + 1).sum();
        assert!(total_nodes >= 10);
    }

    #[test]
    fn test_segment_two_clusters() {
        let graph = make_two_cluster_graph();
        let segmenter = PhraseSegmenter::new(4);
        let phrases = segmenter.segment(&graph).unwrap();
        assert!(
            phrases.len() >= 2,
            "should find at least 2 phrases for 2 clusters"
        );
    }

    #[test]
    fn test_phrase_fields() {
        let graph = make_graph(5);
        let segmenter = PhraseSegmenter::new(2);
        let phrases = segmenter.segment(&graph).unwrap();
        for phrase in &phrases {
            assert!(!phrase.label.is_empty());
            assert!(phrase.average_energy >= 0.0);
            assert!(!phrase.contour.is_empty());
            assert!(phrase.start_idx <= phrase.end_idx);
        }
    }

    #[test]
    fn test_too_few_nodes() {
        let nodes = vec![ProsodyNode::new(0.0, 1.0, 220.0, 0.25, 3000.0)];
        let graph = ProsodyGraph {
            nodes,
            edges: vec![vec![0.0]],
            laplacian: vec![vec![0.0]],
        };
        let segmenter = PhraseSegmenter::new(4);
        assert!(segmenter.segment(&graph).is_err());
    }

    #[test]
    fn test_single_phrase_when_one_cluster() {
        // Very tightly clustered nodes → likely single phrase
        let nodes: Vec<ProsodyNode> = (0..4)
            .map(|i| ProsodyNode::new(i as f64 * 0.01, 1.0, 220.0, 0.01, 3000.0))
            .collect();
        let graph = ProsodyGraph::build_full(nodes, 10.0).unwrap();
        let segmenter = PhraseSegmenter::new(2);
        let phrases = segmenter.segment(&graph).unwrap();
        assert!(!phrases.is_empty());
    }

    #[test]
    fn test_contour_values() {
        let graph = make_graph(6);
        let segmenter = PhraseSegmenter::new(2);
        let phrases = segmenter.segment(&graph).unwrap();
        // Contour should contain pitch values
        for phrase in &phrases {
            for &val in &phrase.contour {
                assert!(val > 0.0);
            }
        }
    }

    #[test]
    fn test_three_cluster_graph() {
        let mut nodes = Vec::new();
        for i in 0..4 {
            nodes.push(ProsodyNode::new(i as f64 * 0.3, 1.0, 200.0, 0.15, 2500.0));
        }
        for i in 0..4 {
            nodes.push(ProsodyNode::new(
                8.0 + i as f64 * 0.3,
                0.8,
                300.0,
                0.15,
                3500.0,
            ));
        }
        for i in 0..4 {
            nodes.push(ProsodyNode::new(
                16.0 + i as f64 * 0.3,
                0.6,
                400.0,
                0.15,
                4500.0,
            ));
        }
        let graph = ProsodyGraph::build_full(nodes, 1.0).unwrap();
        let segmenter = PhraseSegmenter::new(5);
        let phrases = segmenter.segment(&graph).unwrap();
        assert!(phrases.len() >= 2);
    }
}
