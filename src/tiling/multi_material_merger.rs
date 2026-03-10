use image::RgbaImage;
use tracing::info;

use crate::config::TextureConfig;
use crate::tiling::texture_compress;
use crate::types::{IndexedMesh, MaterialLibrary, TextureData};

/// Result of merging multiple meshes with different materials into one.
pub struct MergedMeshResult {
    /// Single merged mesh with all UVs remapped to the unified atlas.
    pub mesh: IndexedMesh,
    /// Updated material library with only the merged atlas texture.
    pub materials: MaterialLibrary,
}

/// Result of LOD-aware merging with multiple texture resolution levels.
pub struct LodMergedResult {
    /// Single merged mesh with UVs remapped (same UV layout for all LOD levels).
    pub mesh: IndexedMesh,
    /// Material libraries for each LOD level (index 0 = highest res, higher = lower res).
    pub lod_materials: Vec<MaterialLibrary>,
}

/// Merge multiple meshes with different materials into a single mesh with a unified texture atlas.
///
/// This is essential for ODM-style models where the OBJ has multiple materials,
/// each pointing to different regions of texture atlases. After spatial subdivision,
/// triangles from different materials get mixed into the same tile, causing texture confusion
/// if not pre-merged into a single atlas.
pub fn merge_multi_material_meshes(
    meshes: &[IndexedMesh],
    materials: &MaterialLibrary,
    config: &TextureConfig,
) -> Option<MergedMeshResult> {
    if meshes.is_empty() {
        return None;
    }

    // Collect all unique textures and their mesh associations
    let mut texture_infos: Vec<TextureInfo> = Vec::new();
    
    for (mesh_idx, mesh) in meshes.iter().enumerate() {
        if !mesh.has_uvs() {
            continue;
        }
        
        let tex_data = mesh.material_index
            .and_then(|mi| materials.materials.get(mi))
            .and_then(|m| m.base_color_texture)
            .and_then(|ti| materials.textures.get(ti));
        
        if let Some(tex) = tex_data {
            // Decode texture
            if let Some(img) = decode_texture(tex) {
                let (w, h) = img.dimensions();
                texture_infos.push(TextureInfo {
                    mesh_idx,
                    image: img,
                    resolution: w.max(h),
                });
            }
        }
    }

    if texture_infos.is_empty() {
        // No textures to merge, just combine meshes without UV remapping
        let merged = simple_merge_meshes(meshes);
        return Some(MergedMeshResult {
            mesh: merged,
            materials: materials.clone(),
        });
    }

    info!(
        texture_count = texture_infos.len(),
        mesh_count = meshes.len(),
        "Merging multi-material meshes into unified atlas"
    );

    // Calculate atlas layout
    let placements = calculate_atlas_layout(&texture_infos, config.max_size);
    let atlas_size = compute_atlas_size(&placements);

    // Create unified atlas
    let atlas_image = composite_unified_atlas(&texture_infos, &placements, atlas_size);

    // Merge meshes with UV remapping
    let merged_mesh = merge_with_uv_remap(meshes, &texture_infos, &placements, atlas_size);

    // Compress atlas
    let atlas_texture = texture_compress::compress_texture(&atlas_image, config);

    // Create new material library with single material
    let mut new_materials = MaterialLibrary::default();
    new_materials.textures.push(atlas_texture);
    new_materials.materials.push(crate::types::PBRMaterial {
        name: "merged_atlas".to_string(),
        base_color: [1.0, 1.0, 1.0, 1.0],
        base_color_texture: Some(0),
        metallic: 0.0,
        roughness: 1.0,
    });

    Some(MergedMeshResult {
        mesh: merged_mesh,
        materials: new_materials,
    })
}

struct TextureInfo {
    mesh_idx: usize,
    image: RgbaImage,
    /// Original texture resolution (max dimension)
    resolution: u32,
}

struct AtlasPlacement {
    mesh_idx: usize,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    orig_width: u32,
    orig_height: u32,
}

fn decode_texture(tex: &TextureData) -> Option<RgbaImage> {
    if let Ok(img) = image::load_from_memory(&tex.data) {
        return Some(img.to_rgba8());
    }
    
    let pixel_count = (tex.width * tex.height) as usize;
    if tex.data.len() == pixel_count * 4 {
        return RgbaImage::from_raw(tex.width, tex.height, tex.data.clone());
    }
    if tex.data.len() == pixel_count * 3 {
        let mut rgba = Vec::with_capacity(pixel_count * 4);
        for chunk in tex.data.chunks_exact(3) {
            rgba.extend_from_slice(chunk);
            rgba.push(255);
        }
        return RgbaImage::from_raw(tex.width, tex.height, rgba);
    }
    None
}

fn calculate_atlas_layout(textures: &[TextureInfo], max_size: u32) -> Vec<AtlasPlacement> {
    // Respect user's --texture-max-size setting, cap at 8K for decoder compatibility
    // For 55 textures with 2K max: grid=8, each texture ~256px in a 2K atlas
    // For 55 textures with 4K max: grid=8, each texture ~512px in a 4K atlas
    let max_atlas_size = max_size.min(8192);
    
    let mut placements = Vec::new();
    let mut current_x = 0u32;
    let mut current_y = 0u32;
    let mut row_height = 0u32;
    
    // Calculate target size per texture based on original resolution
    // For 55 textures with max 2048px each: grid_size=8, 16K/8 = 2048px each
    let total_textures = textures.len() as u32;
    let grid_size = (total_textures as f32).sqrt().ceil() as u32;
    
    // Use actual max resolution from input textures - NO artificial limit
    let max_input_res = textures.iter().map(|t| t.resolution).max().unwrap_or(2048);
    let target_size_per_texture = if total_textures > 0 {
        // Target the original resolution, up to what fits in the atlas
        // Remove the .min(2048) limit to preserve full resolution
        (max_atlas_size / grid_size).max(256).min(max_input_res)
    } else {
        2048
    };
    
    info!(
        total_textures,
        grid_size,
        target_size_per_texture,
        max_atlas_size,
        max_input_res,
        "Calculating atlas layout"
    );
    
    for tex_info in textures.iter() {
        let (orig_w, orig_h) = tex_info.image.dimensions();
        
        // Scale down to fit
        let scale = (target_size_per_texture as f32 / orig_w.max(orig_h) as f32).min(1.0);
        let w = ((orig_w as f32 * scale) as u32).max(1);
        let h = ((orig_h as f32 * scale) as u32).max(1);
        
        // Check if we need to start a new row
        if current_x + w > max_atlas_size && current_x > 0 {
            current_x = 0;
            current_y += row_height;
            row_height = 0;
        }
        
        placements.push(AtlasPlacement {
            mesh_idx: tex_info.mesh_idx,
            x: current_x,
            y: current_y,
            width: w,
            height: h,
            orig_width: orig_w,
            orig_height: orig_h,
        });
        
        current_x += w;
        row_height = row_height.max(h);
    }
    
    placements
}

fn compute_atlas_size(placements: &[AtlasPlacement]) -> u32 {
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    
    for p in placements {
        max_x = max_x.max(p.x + p.width);
        max_y = max_y.max(p.y + p.height);
    }
    
    // Round up to power of 2, cap at 8K for decoder compatibility
    let size = max_x.max(max_y);
    size.next_power_of_two().min(8192)
}

fn composite_unified_atlas(
    textures: &[TextureInfo],
    placements: &[AtlasPlacement],
    atlas_size: u32,
) -> RgbaImage {
    let mut atlas = RgbaImage::new(atlas_size, atlas_size);
    
    for (tex_info, placement) in textures.iter().zip(placements.iter()) {
        // Resize texture if needed
        let resized = if placement.width != placement.orig_width || placement.height != placement.orig_height {
            image::imageops::resize(
                &tex_info.image,
                placement.width,
                placement.height,
                image::imageops::FilterType::Lanczos3,
            )
        } else {
            tex_info.image.clone()
        };
        
        // Copy texture to atlas position
        for y in 0..placement.height {
            for x in 0..placement.width {
                let pixel = resized.get_pixel(x, y);
                let ax = placement.x + x;
                let ay = placement.y + y;
                if ax < atlas_size && ay < atlas_size {
                    atlas.put_pixel(ax, ay, *pixel);
                }
            }
        }
    }
    
    atlas
}

fn merge_with_uv_remap(
    meshes: &[IndexedMesh],
    texture_infos: &[TextureInfo],
    placements: &[AtlasPlacement],
    atlas_size: u32,
) -> IndexedMesh {
    // Build mesh_idx -> placement lookup
    let mut placement_map: std::collections::HashMap<usize, &AtlasPlacement> = 
        std::collections::HashMap::new();
    for p in placements {
        placement_map.insert(p.mesh_idx, p);
    }

    let atlas_f = atlas_size as f32;
    
    let mut all_positions = Vec::new();
    let mut all_normals = Vec::new();
    let mut all_uvs = Vec::new();
    let mut all_colors = Vec::new();
    let mut all_indices = Vec::new();
    
    for (mesh_idx, mesh) in meshes.iter().enumerate() {
        let vertex_offset = (all_positions.len() / 3) as u32;
        
        // Copy positions
        all_positions.extend_from_slice(&mesh.positions);
        
        // Copy normals
        if mesh.has_normals() {
            all_normals.extend_from_slice(&mesh.normals);
        }
        
        // Copy colors
        if mesh.has_colors() {
            all_colors.extend_from_slice(&mesh.colors);
        }
        
        // Remap UVs if we have a placement for this mesh
        if mesh.has_uvs() {
            if let Some(placement) = placement_map.get(&mesh_idx) {
                // Remap UVs to atlas space
                for uv in mesh.uvs.chunks_exact(2) {
                    let old_u = uv[0];
                    let old_v = uv[1];
                    
                    // Map from [0,1] in original texture to atlas position
                    let new_u = (old_u * placement.width as f32 + placement.x as f32) / atlas_f;
                    let new_v = (old_v * placement.height as f32 + placement.y as f32) / atlas_f;
                    
                    all_uvs.push(new_u);
                    all_uvs.push(new_v);
                }
            } else {
                // No texture for this mesh, keep original UVs
                all_uvs.extend_from_slice(&mesh.uvs);
            }
        }
        
        // Offset and copy indices
        for &idx in &mesh.indices {
            all_indices.push(idx + vertex_offset);
        }
    }
    
    IndexedMesh {
        positions: all_positions,
        normals: all_normals,
        uvs: all_uvs,
        colors: all_colors,
        indices: all_indices,
        material_index: Some(0), // Point to the merged material
    }
}

fn simple_merge_meshes(meshes: &[IndexedMesh]) -> IndexedMesh {
    let mut result = IndexedMesh::default();
    
    for mesh in meshes {
        let vertex_offset = (result.positions.len() / 3) as u32;
        
        result.positions.extend_from_slice(&mesh.positions);
        
        if result.normals.is_empty() || mesh.has_normals() {
            result.normals.extend_from_slice(&mesh.normals);
        }
        
        if result.uvs.is_empty() || mesh.has_uvs() {
            result.uvs.extend_from_slice(&mesh.uvs);
        }
        
        if result.colors.is_empty() || mesh.has_colors() {
            result.colors.extend_from_slice(&mesh.colors);
        }
        
        for &idx in &mesh.indices {
            result.indices.push(idx + vertex_offset);
        }
        
        if result.material_index.is_none() {
            result.material_index = mesh.material_index;
        }
    }
    
    result
}

/// Merge multiple meshes with LOD-aware texture atlases.
/// Creates multiple material libraries with different texture resolutions for each LOD level.
/// All LOD levels share the same UV layout, just with different resolution textures.
pub fn merge_multi_material_meshes_with_lod(
    meshes: &[IndexedMesh],
    materials: &MaterialLibrary,
    config: &TextureConfig,
    lod_levels: u32,
) -> Option<LodMergedResult> {
    if meshes.is_empty() {
        return None;
    }

    // Collect all textures with resolution info
    let mut texture_infos: Vec<TextureInfo> = Vec::new();
    
    for (mesh_idx, mesh) in meshes.iter().enumerate() {
        if !mesh.has_uvs() {
            continue;
        }
        
        let tex_data = mesh.material_index
            .and_then(|mi| materials.materials.get(mi))
            .and_then(|m| m.base_color_texture)
            .and_then(|ti| materials.textures.get(ti));
        
        if let Some(tex) = tex_data {
            if let Some(img) = decode_texture(tex) {
                let (w, h) = img.dimensions();
                texture_infos.push(TextureInfo {
                    mesh_idx,
                    image: img,
                    resolution: w.max(h),
                });
            }
        }
    }

    if texture_infos.is_empty() {
        let merged = simple_merge_meshes(meshes);
        return Some(LodMergedResult {
            mesh: merged,
            lod_materials: vec![materials.clone()],
        });
    }

    info!(
        texture_count = texture_infos.len(),
        mesh_count = meshes.len(),
        lod_levels,
        "Merging multi-material meshes with LOD support"
    );

    // Calculate atlas layout at highest resolution
    let placements = calculate_atlas_layout(&texture_infos, config.max_size);
    let atlas_size = compute_atlas_size(&placements);

    // Merge meshes with UV remapping (same UVs for all LOD levels)
    let merged_mesh = merge_with_uv_remap(meshes, &texture_infos, &placements, atlas_size);

    // Generate multiple LOD material libraries with different resolutions
    let mut lod_materials = Vec::new();
    
    for lod in 0..lod_levels {
        // Scale factor: LOD 0 = full res, LOD 1 = 1/2, LOD 2 = 1/4, etc.
        let scale_factor = 1.0 / (1 << lod) as f32;
        let lod_atlas_size = ((atlas_size as f32 * scale_factor) as u32).max(256);
        
        // Create scaled atlas
        let lod_atlas = create_lod_atlas(&texture_infos, &placements, atlas_size, lod_atlas_size);
        
        // Compress atlas
        let atlas_texture = texture_compress::compress_texture(&lod_atlas, config);
        
        // Create material library for this LOD
        let mut mat_lib = MaterialLibrary::default();
        mat_lib.textures.push(atlas_texture);
        mat_lib.materials.push(crate::types::PBRMaterial {
            name: format!("merged_atlas_lod{}", lod),
            base_color: [1.0, 1.0, 1.0, 1.0],
            base_color_texture: Some(0),
            metallic: 0.0,
            roughness: 1.0,
        });
        
        lod_materials.push(mat_lib);
        
        info!(lod, atlas_size = lod_atlas_size, "Created LOD atlas");
    }

    Some(LodMergedResult {
        mesh: merged_mesh,
        lod_materials,
    })
}

/// Create atlas at a specific LOD resolution
fn create_lod_atlas(
    textures: &[TextureInfo],
    placements: &[AtlasPlacement],
    full_atlas_size: u32,
    target_size: u32,
) -> RgbaImage {
    // First create full resolution atlas
    let full_atlas = composite_unified_atlas(textures, placements, full_atlas_size);
    
    // Then downscale if needed
    if target_size < full_atlas_size {
        image::imageops::resize(
            &full_atlas,
            target_size,
            target_size,
            image::imageops::FilterType::Lanczos3,
        )
    } else {
        full_atlas
    }
}
