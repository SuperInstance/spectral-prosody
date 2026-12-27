# spectral-prosody

**Spectral graph theory applied to metrical patterns across languages.**

Poetry traditions and spoken phrases can both be drawn as graphs. This crate builds those graphs and reads the eigenvalues of their Laplacians.

## Install

See crates.io for the current version: `cargo add spectral-prosody`.

## Speech and beats

```rust
use spectral_prosody::*;

// time, energy, pitch (Hz), duration, spectral centroid
let nodes: Vec<ProsodyNode> = (0..8)
    .map(|i| ProsodyNode::new(i as f64 * 0.5, 1.0, 220.0 + i as f64 * 5.0, 0.25, 3000.0))
    .collect();
let graph = ProsodyGraph::build_knn(nodes, 3, 1.0).unwrap();
let layers = RhythmExtractor::new(5).extract(&graph).unwrap(); // smallest eigenvalues first
let phrases = PhraseSegmenter::new(4).segment(&graph).unwrap(); // runs of consecutive nodes
let notes = layers_to_midi(&layers, &graph.nodes, 120.0).unwrap();
```

## Modules

| Module | Description |
|---|---|
| `metrical_graph` | Construct weighted graphs from poetic corpora. Nodes = lines, edges = metrical similarity, weights = syllable distance. |
| `laplacian_scan` | Compute graph Laplacian eigenvalues for poetic traditions. Each tradition = point in spectral space. |
| `rhyme_adjacency` | Encode rhyme schemes as adjacency matrices. ABAB, AABB, ABBA, and free verse produce distinct spectral radii. |
| `tradition_embedding` | Low-dimensional spectral embeddings of poetic traditions. Visualize the "space of all poetry". |
| `iso_breath` | Test the conjecture that breath-constrained meters produce isospectral graphs regardless of language. |
| `dial_scan` | Connect to dial-theory: spectral distance between traditions as a dial dimension. |
| `linalg` | Gaussian elimination and Jacobi eigenvalue method from scratch. No external math dependencies. |
| `prosody`, `rhythm`, `phrase` | Time-proximity graph of beats or syllables, its low eigenpairs, and phrase cuts. |
| `feature`, `midi` | Energy, spectral centroid and autocorrelation pitch; export as MIDI notes. |

## Core Types

```rust
use spectral_prosody::*;

// A line of poetry with metrical information
let line = MetricalLine::new(
    vec![1.0; 10],                                        // syllable durations
    vec![false, true, false, true, false, true, false, true, false, true], // iambic stress
    "English".into(),
);

// Build a graph from multiple lines
let lines = vec![line.clone(), line];
let graph = MetricalGraph::from_lines(&lines).unwrap();

// Extract spectral signature
let signature = laplacian_scan::SpectralSignature::from_graph(&graph, "English Iambic Pentameter");
println!("Fiedler value: {}", signature.fiedler_value());
println!("Spectral radius: {}", signature.spectral_radius());

// Classify rhyme schemes
let abab = RhymeScheme::from_str("ABAB");
println!("Spectral radius: {}", abab.spectral_radius());

// Compare traditions spectrally
let sig_en = signature;
let sig_fr = laplacian_scan::SpectralSignature::from_graph(&graph, "French");
let distance = sig_en.distance_to(&sig_fr);
let similarity = sig_en.cosine_similarity(&sig_fr);
```

## Mathematical Foundation

### Graph Construction
Lines of poetry become nodes. Edge weights encode metrical similarity:

```text
w(i,j) = 0.6 × stress_similarity(i,j) + 0.4 × (1 − min(syllable_distance(i,j), 10) / 10)
```

### Laplacian Eigenvalues
The unnormalized graph Laplacian `L = D - A` encodes metrical structure in its spectrum:
- **λ₁ = 0** (always, for connected components)
- **λ₂ (Fiedler value)** = algebraic connectivity, measures metrical coherence
- **λ_max** = spectral radius, relates to rhythmic complexity

### Jacobi Eigenvalue Method
Eigenvalues are computed via the Jacobi iterative method — rotations annihilate off-diagonal entries of the symmetric Laplacian matrix. Converges for all real symmetric matrices.

### Cheeger bound
For the normalized Laplacian, the conductance `h` of a graph satisfies

```text
λ₂/2 ≤ h ≤ √(2λ₂)
```

`cheeger_constant()` returns the upper bound `√(2λ₂)`, not `h` itself. `expected_traversal_time()` is Kemeny's constant of the random walk, Σ 1/λ over the non-zero eigenvalues, and is infinite for a graph that is not connected.

### Iso-Breath Conjecture
The conjecture is that meters constrained by breath produce isospectral graphs regardless of language. This crate does not test it. An earlier example built each tradition from three identical lines, which gives the same complete graph for every tradition whatever the metre, so it was removed.

### Rhyme schemes
ABAB, AABB and ABBA are all two pairs of rhyming lines, so their graphs have the same spectrum. `classify()` tells them apart by position, not by eigenvalues.

### Dial Theory
Each eigenvalue index becomes a "dial dimension" along which traditions vary.

## Limits
- At most 1024 lines or nodes. Where a number cannot be computed the result is NaN, empty or an error.
- Pitch is found per frame (up to 16384 samples) and only for periods up to half a frame.

## Testing

```bash
cargo test
```

The tests cover:
- Metrical graph construction and Laplacian properties
- Jacobi eigenvalue computation (identity, 2×2, 3×3 path graph)
- Gaussian elimination (identity, general, singular)
- Rhyme scheme spectral classification (ABAB, AABB, ABBA, free verse)
- Spectral clustering and tradition classification
- Cheeger constant computation
- Random walk traversal time (Kemeny's constant)
- Tradition embedding and dimensionality reduction
- Dial-space construction and proximity ranking
- Serde roundtrips for all public types

## Dependencies

- `serde` — serialization for all public types
- `serde_json` — test-only JSON roundtrips

No external math libraries. All linear algebra implemented from scratch.

## Installation

```toml
[dependencies]
spectral-prosody = "0.2"
```

## Example

See [`examples/basic.rs`](examples/basic.rs) for the smallest working use:

```sh
cargo run --example basic
```

## Links

- API docs: https://docs.rs/spectral-prosody
- crates.io: https://crates.io/crates/spectral-prosody
- Sibling crate: [spectral-est](https://crates.io/crates/spectral-est)
- Sibling crate: [spectral-fleet](https://crates.io/crates/spectral-fleet)
- Sibling crate: [spectral-graph-v2](https://crates.io/crates/spectral-graph-v2)
- Sibling crate: [spectral-conservation](https://crates.io/crates/spectral-conservation)

## License

MIT
