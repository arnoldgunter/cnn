use image::{ImageBuffer, ImageReader, Luma};
use std::error::Error;

// 0: vertical strokes, 1: horizontal strokes, 2: diagonal, 3: bright blob
const KERNELS: [[i32; 9]; 4] = [
    [-1, 2, -1, -1, 2, -1, -1, 2, -1],
    [-1, -1, -1, 2, 2, 2, -1, -1, -1],
    [-1, -1, 2, -1, 2, -1, 2, -1, -1],
    [-1, -1, -1, -1, 8, -1, -1, -1, -1],
];
const KERNEL_NAMES: [&str; 4] = ["vertical", "horizontal", "diagonal", "blob"];
const BIAS: f32 = -1.0;
const FC_BIAS: f32 = 8.0;
// Weight of each 169-value kernel block in the fully connected layer
const FC_BLOCK_WEIGHTS: [f32; 4] = [1.0, -1.0, -2.0, 0.0];

// Renders a square f32 map as grayscale PNG (overwrites existing file).
// Symmetric scaling: min value -> 0 (black), max value -> 255 (white), 0 lands mid gray.
fn render_map(values: &[f32], size: u32, path: &str) {
    let min = values.iter().copied().fold(f32::INFINITY, f32::min);
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let range = max - min;
    let pixel_values: Vec<u8> = values
        .iter()
        .map(|&v| ((v - min) / range * 255.0).clamp(0.0, 255.0) as u8)
        .collect();
    let buffer: ImageBuffer<Luma<u8>, Vec<u8>> =
        ImageBuffer::from_raw(size, size, pixel_values).unwrap();
    buffer.save(path).unwrap();
}

// 3x3 conv + bias + ReLU + 2x2 max-pool: 28x28 image -> 26x26 feature/relu -> 13x13 pool map
fn conv_relu_pool(pixels: &[u8], kernel: &[i32; 9]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    const SIZE: usize = 28;
    let mut feature_map: Vec<f32> = Vec::new();
    let mut relu_map: Vec<f32> = Vec::new();
    for row in 0..SIZE - 2 {
        for col in 0..SIZE - 2 {
            let mut sum = 0.0;
            for ky in 0..3 {
                for kx in 0..3 {
                    let px = pixels[(row + ky) * SIZE + (col + kx)] as f32 / 255.0;
                    sum += px * kernel[ky * 3 + kx] as f32;
                }
            }
            feature_map.push(sum + BIAS);
            relu_map.push((sum + BIAS).max(0.0));
        }
    }

    const RSIZE: usize = 26;
    let mut pool_map: Vec<f32> = Vec::new();
    for row in 0..RSIZE / 2 {
        for col in 0..RSIZE / 2 {
            let mut max = f32::NEG_INFINITY;
            for ky in 0..2 {
                for kx in 0..2 {
                    let v = relu_map[(row * 2 + ky) * RSIZE + (col * 2 + kx)];
                    if v > max {
                        max = v;
                    }
                }
            }
            pool_map.push(max);
        }
    }
    (feature_map, relu_map, pool_map)
}

fn main() -> Result<(), Box<dyn Error>> {
    // Open the file and decode it
    let img = ImageReader::open("src/image_2.png")?.decode()?;
    let pixels = img.to_luma8().into_raw();

    // One 13x13 pool map per kernel
    let mut pool_maps: Vec<Vec<f32>> = Vec::new();
    for (i, kernel) in KERNELS.iter().enumerate() {
        let (feature_map, relu_map, pool_map) = conv_relu_pool(&pixels, kernel);
        let name = KERNEL_NAMES[i];
        render_map(&feature_map, 26, &format!("feature_map_{}.png", name));
        render_map(&relu_map, 26, &format!("relu_map_{}.png", name));
        render_map(&pool_map, 13, &format!("pool_map_{}.png", name));
        pool_maps.push(pool_map);
    }

    // Fully connected layer: 4 x 169 = 676 inputs -> logit -> sigmoid
    let mut fc_input: Vec<f32> = Vec::new();
    let mut fc_weights: Vec<f32> = Vec::new();
    for (map, &w) in pool_maps.iter().zip(FC_BLOCK_WEIGHTS.iter()) {
        fc_input.extend(map);
        fc_weights.extend([w; 169]);
    }
    let logit: f32 = fc_input
        .iter()
        .zip(fc_weights.iter())
        .map(|(v, w)| v * w)
        .sum::<f32>()
        + FC_BIAS;
    let probability = 1.0 / (1.0 + (-logit).exp());
    println!("Logit: {}, P(1) = {}", logit, probability);

    Ok(())
}
