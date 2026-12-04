# CNN – Minimal Neural Network in Rust

Ein handgecodetes neuronales Netzwerk **ohne externe ML-Frameworks** (nur `image` für Bild-IO).

## Ziel

- **Eingabe:** Schwarz-Weiß-Bild, 28 × 28 Pixel (784 Grauwerte, 0.0 = schwarz bis 1.0 = weiß)
- **Ausgabe:** Wahrscheinlichkeit (0.0–1.0), dass das Bild eine **„1"** zeigt

## Start

```bash
cargo run
```

## Aktueller Stand

- Lädt ein PNG-Bild (`src/image.png`) und gibt dessen Abmessungen aus
- Zählt die schwarzen Pixel (Grauwert ≤ 1)
