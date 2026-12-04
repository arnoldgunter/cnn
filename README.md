# CNN – Minimal Neural Network in Rust

A hand-coded neural network **without external ML frameworks** (only `image` for image I/O).

## Goal

- **Input:** grayscale image, 28 × 28 pixels (784 gray values, 0.0 = black to 1.0 = white)
- **Output:** probability (0.0–1.0) that the image shows a **"1"**

## Getting started

```bash
cargo run
```

## Current state

- Loads a PNG image (`src/image.png`) and prints its dimensions
- Counts the black pixels (gray value ≤ 1)
