fn main() {
    use spectral_prosody::*;

    // time, energy, pitch (Hz), duration, spectral centroid
    let nodes: Vec<ProsodyNode> = (0..8)
        .map(|i| ProsodyNode::new(i as f64 * 0.5, 1.0, 220.0 + i as f64 * 5.0, 0.25, 3000.0))
        .collect();
    let graph = ProsodyGraph::build_knn(nodes, 3, 1.0).unwrap();
    let layers = RhythmExtractor::new(5).extract(&graph).unwrap(); // smallest eigenvalues first
    let phrases = PhraseSegmenter::new(4).segment(&graph).unwrap(); // runs of consecutive nodes
    let notes = layers_to_midi(&layers, &graph.nodes, 120.0).unwrap();
    println!(
        "layers={} phrases={} notes={}",
        layers.len(),
        phrases.len(),
        notes.len()
    );
}
