# Changelog

## 0.2.0

- The speech prosody API of 0.1.1 (`ProsodyGraph`, `RhythmExtractor`, `PhraseSegmenter`,
  `estimate_pitch`, MIDI export) is part of the build again, next to the metre tools.
- Rhythm layers are now the smallest eigenvalues (they were the largest), so
  `algebraic_connectivity` and phrase segmentation use the Fiedler vector.
- Phrases are runs of consecutive nodes.
- Pitch uses normalised autocorrelation.
- Unvoiced nodes make no MIDI note.
- Eigenvalues are iterated until converged.
- Kemeny's constant uses the normalized Laplacian; `mds_step` now does classical scaling.
- Rhyme schemes are classified whatever letters are used.
- Unknown or impossible values are NaN, `None` or an error.
- Signature changes: `from_lines`, `from_energy`, `from_spectra`, `estimate_pitch`,
  `frequency_to_midi`, `mean`, `std_dev`, `jacobi_eigenvalues`, `mat_mul`,
  `transpose`, `trace`, `breath_equivalent_line`; `RhythmExtractor` lost its unused settings.
- Removed `test_iso_breath_conjecture` and its identical-line example data.
- Licence is MIT.
