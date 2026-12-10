# CNN – Minimal Neural Network in Rust

A hand-coded neural network **without external ML frameworks** (only `image` for image I/O).

## Goal

- **Input:** grayscale image, 28 × 28 pixels (784 gray values, 0.0 = black to 1.0 = white)
- **Output:** probability (0.0–1.0) that the image shows a **"1"**

## Getting started

```bash
cargo run
```

Reads `src/image_2.png`, prints `Logit: …, P(1) = …` and writes the intermediate
maps as PNGs into the project root (see *Rendering* below).

## Pipeline, step by step

### 1. Load & normalize the input

The PNG is decoded and converted to 8-bit luma (grayscale). Each byte `0..=255`
is normalized to a float `0.0..=1.0` via `pixel as f32 / 255.0`, giving the
784-value input vector (28 × 28, row-major).

### 2. Convolution with 4 hand-picked 3×3 kernels

Each kernel slides over the 28 × 28 image (valid convolution, no padding) and
produces a 26 × 26 **feature map**: `sum(pixel × kernel_weight) + BIAS`.

| # | Name       | Kernel                          | Detects                  |
|---|------------|---------------------------------|--------------------------|
| 0 | vertical   | `[-1,2,-1, -1,2,-1, -1,2,-1]`   | vertical strokes (the "1") |
| 1 | horizontal | `[-1,-1,-1, 2,2,2, -1,-1,-1]`   | horizontal bars (a "3" has them, a "1" doesn't) |
| 2 | diagonal   | `[-1,-1,2, -1,2,-1, 2,-1,-1]`   | anti-diagonal strokes (the "2") |
| 3 | blob       | `[-1,-1,-1, -1,8,-1, -1,-1,-1]`  | bright spot / mass in the image |

The per-pixel `BIAS = -1.0` shifts every convolution result down, so weak
background responses fall below zero.

### 3. ReLU

`max(0, x)` per feature-map value: everything negative becomes 0. This is the
**ReLU map** (26 × 26).

### 4. 2×2 max-pooling

The 26 × 26 ReLU map is downsampled to **13 × 13 = 169 values** by taking the
maximum of each non-overlapping 2 × 2 window — only the strongest reaction
survives. This is the **pool map**.

### 5. Fully connected layer (the actual decision)

The 4 pool maps are flattened and concatenated: `4 × 169 = 676` inputs.
Each kernel block gets one weight (`FC_BLOCK_WEIGHTS = [1.0, -1.0, -2.0, 0.0]`):

- **+1.0** on the vertical map — a "1" has a strong vertical stroke
- **−1.0** on the horizontal map — a "1" has no continuous horizontal bar
- **−2.0** on the diagonal map — a "2" has a diagonal, a "1" doesn't
- **0.0** on the blob map (informational only)

```
logit = Σ(pooled_value × weight) + FC_BIAS      (FC_BIAS = 8.0)
```

### 6. Sigmoid → probability

```
P(1) = 1 / (1 + e^(−logit))
```

`P(1) > 0.5` means the network sees a "1".

## Rendering (for the presentation)

`render_map()` saves any square `f32` map as a grayscale PNG, overwriting
existing files. Scaling is **symmetric min–max**: the map's minimum → 0 (black),
maximum → 255 (white), so 0 lands mid-gray and negative values appear dark
gray. Per kernel, three images are written, named by edge type:

```
feature_map_{vertical,horizontal,diagonal,blob}.png   26 × 26, after conv + bias
relu_map_{…}.png                                       26 × 26, after ReLU
pool_map_{…}.png                                       13 × 13, after max-pooling
```

## Current results

| Image          | P(1)   | Note              |
|----------------|--------|-------------------|
| `image_2.png`  | 0.984  | a "1" → detected  |
| `image.png`    | 0.692  | borderline        |
| `image_3.png`  | ~1e-5  | not a "1"         |
| `image_4.png`  | ~8e-7  | a "2" → rejected  |
