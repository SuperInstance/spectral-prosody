//! # Spectral Prosody
//!
//! Two sets of tools built on graph Laplacian spectra: speech and beat prosody
//! (time-proximity graphs, phrase segmentation, pitch, MIDI) and verse metre
//! (graphs of lines, rhyme schemes, distances between traditions).

#![allow(clippy::needless_range_loop, clippy::should_implement_trait)]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

pub mod dial_scan;
pub mod iso_breath;
pub mod laplacian_scan;
pub mod linalg;
pub mod metrical_graph;
pub mod rhyme_adjacency;
pub mod tradition_embedding;

pub mod error;
pub mod feature;
pub mod midi;
pub mod phrase;
pub mod prosody;
pub mod rhythm;

pub use error::ProsodyError;
pub use feature::{estimate_pitch, ProsodyFeature};
pub use midi::{frequency_to_midi, layers_to_midi, midi_to_frequency, notes_to_csv, MidiNote};
pub use phrase::{Phrase, PhraseSegmenter};
pub use prosody::{graph_from_features, ProsodyGraph, ProsodyNode};
pub use rhythm::{algebraic_connectivity, RhythmExtractor, RhythmLayer};

pub use laplacian_scan::SpectralSignature;
pub use metrical_graph::{MetricalGraph, MetricalLine};
pub use rhyme_adjacency::RhymeScheme;
pub use tradition_embedding::TraditionEmbedding;
