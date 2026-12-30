//! CPU-side RGBA8 texture decoding and procedural texture helpers.

use crate::io::AssetError;

/// Decoded RGBA8 texture pixels ready for GPU upload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextureData {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
    pub srgb: bool,
}

/// Decodes encoded image bytes (PNG, JPEG) into an RGBA8 [`TextureData`].
pub fn decode_image_bytes(bytes: &[u8], srgb: bool) -> Result<TextureData, AssetError> {
    let image = image::load_from_memory(bytes)
        .map_err(|err| AssetError::Decode(format!("failed to decode image bytes: {err}")))?;
    let rgba = image.to_rgba8();
    let (width, height) = rgba.dimensions();
    Ok(TextureData {
        width,
        height,
        rgba8: rgba.into_raw(),
        srgb,
    })
}

/// Creates a 1x1 solid-color RGBA8 texture.
pub fn solid_rgba_texture(rgba: [u8; 4], srgb: bool) -> TextureData {
    TextureData {
        width: 1,
        height: 1,
        rgba8: rgba.to_vec(),
        srgb,
    }
}
