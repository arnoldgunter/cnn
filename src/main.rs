use image::{GenericImageView, ImageReader};
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    // Open the file and decode it
    let img = ImageReader::open("/home/ich/Dokumente/Coding/Privat/cnn/src/image.png")?.decode()?;

    // Access basic properties
    let (width, height) = img.dimensions();
    println!("Dimensions: {}x{}", width, height);
    println!("Color type: {:?}", img.color());

    // Convert to raw LUMA 8 bytes
    let luma_bytes = img.to_luma8().into_raw();
    let mut black_pixels:u32 = 0;
    for luma_byte in 0..luma_bytes.len() {
        if luma_bytes[luma_byte] <= 1 {
            println!("black.");
            black_pixels += 1;
        }
    }

    println!("Black pixels: {}", black_pixels);
    
    // println!("Decoded pixel buffer length: {:?} bytes", luma_bytes);

    Ok(())
}
