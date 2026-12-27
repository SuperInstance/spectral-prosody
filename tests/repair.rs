use spectral_prosody::*;

fn nodes(times: &[f64]) -> Vec<ProsodyNode> {
    times
        .iter()
        .map(|&t| ProsodyNode::new(t, 1.0, 220.0, 0.2, 1000.0))
        .collect()
}

#[test]
fn connectivity_is_the_second_smallest_eigenvalue() {
    let g = ProsodyGraph::build_full(nodes(&[0.0, 1.0, 2.0, 3.0, 4.0]), 1.0).unwrap();
    let c = algebraic_connectivity(&g).unwrap();
    assert!((c - 0.42).abs() < 0.01, "{c}");
}

#[test]
fn phrases_split_at_the_long_pause() {
    let g =
        ProsodyGraph::build_full(nodes(&[0.0, 0.5, 1.0, 1.5, 4.0, 4.5, 5.0, 5.5]), 1.0).unwrap();
    let p = PhraseSegmenter {
        max_phrases: 2,
        num_layers: 4,
    }
    .segment(&g)
    .unwrap();
    let spans: Vec<_> = p.iter().map(|p| (p.start_idx, p.end_idx)).collect();
    assert_eq!(spans, [(0, 3), (4, 7)]);
}

#[test]
fn a_100_hz_sine_is_heard_as_100_hz() {
    let s: Vec<f64> = (0..320)
        .map(|i| (std::f64::consts::TAU * 100.0 * i as f64 / 8000.0).sin())
        .collect();
    let p = estimate_pitch(&s, 8000.0, 320, 50.0, 1000.0)
        .unwrap()
        .values[0];
    assert!((p - 100.0).abs() < 2.0, "{p}");
}

#[test]
fn an_unvoiced_node_makes_no_note() {
    let mut n = nodes(&[0.0, 1.0]);
    for x in &mut n {
        x.pitch = 0.0;
    }
    let layer = RhythmLayer {
        eigenvalue: 0.0,
        eigenvector: vec![1.0, 1.0],
        period: 1.0,
        strength: 1.0,
    };
    assert!(layers_to_midi(&[layer], &n, 120.0).unwrap().is_empty());
}

#[test]
fn eigenvalues_of_a_larger_graph_have_converged() {
    let mut x = 7u64;
    let lines: Vec<MetricalLine> = (0..60)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            let stress = (0..8).map(|i| x >> (40 + i) & 1 == 1).collect();
            MetricalLine::new(vec![(x >> 33) as f64 % 5.0; 8], stress, "x".into())
        })
        .collect();
    let g = MetricalGraph::from_lines(&lines).unwrap();
    let frob: f64 = g.laplacian().iter().flatten().map(|v| v * v).sum();
    let e = laplacian_scan::SpectralSignature::from_graph(&g, "x").spectral_energy();
    assert!((e - frob).abs() < 1e-9 * frob, "{e} {frob}");
}

#[test]
fn kemeny_constant_of_three_alike_lines() {
    let line = MetricalLine::new(vec![1.0; 4], vec![true; 4], "x".into());
    let g = MetricalGraph::from_lines(&[line.clone(), line.clone(), line]).unwrap();
    let k = g.expected_traversal_time();
    assert!((k - 4.0 / 3.0).abs() < 1e-9, "{k}");
}

#[test]
fn a_rhyme_scheme_is_the_same_under_other_letters() {
    assert_eq!(
        RhymeScheme::from_str("CDCD").classify(),
        RhymeScheme::from_str("ABAB").classify()
    );
}

#[test]
fn distance_to_an_unknown_tradition_is_not_zero() {
    let s = laplacian_scan::SpectralSignature {
        eigenvalues: vec![0.0, 1.0],
        tradition: "a".into(),
    };
    let space = dial_scan::DialSpace::from_signatures(&[s], 2);
    assert!(space.full_dial_distance("a", "nobody").is_nan());
}

#[test]
fn mds_keeps_the_distances() {
    let d = vec![
        vec![0.0, 3.0, 4.0],
        vec![3.0, 0.0, 5.0],
        vec![4.0, 5.0, 0.0],
    ];
    let c = tradition_embedding::mds_step(&d, &[], 2);
    for i in 0..3 {
        for j in 0..3 {
            let got = ((c[i][0] - c[j][0]).powi(2) + (c[i][1] - c[j][1]).powi(2)).sqrt();
            assert!((got - d[i][j]).abs() < 1e-6, "{i} {j} {got}");
        }
    }
}
