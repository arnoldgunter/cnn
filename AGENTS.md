# AGENTS.md

Dies ist ein handgecodetes Rust-Projekt, das mit **Cargo** gebaut und verwaltet wird (`cargo build`, `cargo run`, `cargo test`).

## Projektziel

Ein **minimales neuronales Netzwerk** (ohne externe ML-Frameworks, alles von Hand implementiert):

- **Eingabe:** ein Schwarz-Weiß-Bild der Größe **28 x 28** Pixel (z. B. 784 Grauwerte als `f32`/`f64`, typischerweise 0.0 = schwarz bis 1.0 = weiß).
- **Ausgabe:** eine **Wahrscheinlichkeit** (0.0 bis 1.0), dass das Eingabebild eine **„1"** darstellt.
