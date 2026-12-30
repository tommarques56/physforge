//! Native 3D CAD/Mesh Loader (.glb/.gltf + EXT_meshopt_compression, .stl, .obj)
//! + Procedural Engineering Primitives + Live 3D Structural Deformation & Scalar Mapping.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3};
use std::path::Path;

use crate::protocol::DecodedField;

pub const MESH_BASE_EXTENT: f32 = 0.44;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct MeshVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
}

/// Canonical 3D mesh normalized to fit in [-0.5, 0.5]^3 (centered at origin) in Scene 3D space (Y-up).
#[derive(Clone, Debug)]
pub struct CanonicalMesh {
    pub name: String,
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub base_colors: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
    /// True if built-in analytical shape whose size is already physical (not scaled by MESH_BASE_EXTENT)
    pub is_physical_primitive: bool,
}

impl CanonicalMesh {
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Sample area-weighted surface points in PHYSICAL coordinates (x=X_s, y=Z_s, z=Y_s) for GPU SDF building.
    pub fn sample_surface_points_physical(&self, max_pts: usize) -> Vec<f32> {
        let tri_count = self.indices.len() / 3;
        if tri_count == 0 {
            return vec![];
        }
        let stride = (tri_count / 3000).max(1);
        let mut tris: Vec<(Vec3, Vec3, Vec3, f32)> = Vec::new();
        let mut total_area = 0.0f32;

        let mut t = 0;
        while t < tri_count {
            let a = self.positions[self.indices[t * 3] as usize];
            let b = self.positions[self.indices[t * 3 + 1] as usize];
            let c = self.positions[self.indices[t * 3 + 2] as usize];
            let area = 0.5 * (b - a).cross(c - a).length();
            if area > 1e-10 {
                total_area += area;
                tris.push((a, b, c, total_area));
            }
            t += stride;
        }
        if tris.is_empty() || total_area <= 0.0 {
            return vec![];
        }

        let mut out = Vec::with_capacity(max_pts * 3);
        let mut rng_state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_f32 = || -> f32 {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            ((rng_state >> 40) as f32) / ((1u32 << 24) as f32)
        };

        for _ in 0..max_pts {
            let r_area = next_f32() * total_area;
            let idx = tris.partition_point(|tr| tr.3 < r_area).min(tris.len() - 1);
            let (a, b, c, _) = tris[idx];
            let r1 = next_f32().sqrt();
            let r2 = next_f32();
            let p = a * (1.0 - r1) + b * (r1 * (1.0 - r2)) + c * (r1 * r2);
            // Scene (X, Y=up, Z) -> Physical (x=X, y=Z, z=Y)
            out.push(p.x);
            out.push(p.z);
            out.push(p.y);
        }
        out
    }

    /// Transform canonical mesh to world scene space, apply LIVE 3D STRUCTURAL FLEXION DISPLACEMENT,
    /// and paint live scalar physics fields (Von Mises, Temperature, Pressure, Displacement, Custom PDE)!
    pub fn build_render_vertices(
        &self,
        cx: f32,
        cy: f32,
        cz: f32,
        scale: f32,
        yaw: f32,
        pitch: f32,
        field: Option<&DecodedField>,
        scalar_channel: Option<usize>,
        colormap: Colormap,
        deform_amp: f32,
        enable_deform: bool,
    ) -> Vec<MeshVertex> {
        let s = if self.is_physical_primitive {
            scale
        } else {
            MESH_BASE_EXTENT * scale
        };
        // Matches engine/geometry.py rotation order (yaw around Z_phys = Y_scene, pitch around Y_phys = Z_scene)
        let rot = Quat::from_euler(glam::EulerRot::YZX, -yaw, -pitch, 0.0);
        let center_scene = Vec3::new(cx - 1.0, cz - 0.5, cy - 0.5);

        let (sc_min, sc_max) = match (field, scalar_channel) {
            (Some(f), Some(ch)) => f.channel_minmax(ch),
            _ => (0.0, 1.0),
        };
        let sc_span = (sc_max - sc_min).max(1e-6);

        let disp_ch = if enable_deform {
            field.and_then(|f| {
                Some((
                    f.channel_index("dx_m")?,
                    f.channel_index("dy_m")?,
                    f.channel_index("dz_m")?,
                ))
            })
        } else {
            None
        };

        // Auto-normalize visual flexion amplitude so even realistic sub-mm steel bending is crystal clear!
        let max_disp_m = if let (Some(f), Some((dx_c, dy_c, dz_c))) = (field, disp_ch) {
            let mut m = 0.0f32;
            let n = f.channels[dx_c].len();
            for k in (0..n).step_by(4) {
                let d = (f.channels[dx_c][k].powi(2) + f.channels[dy_c][k].powi(2) + f.channels[dz_c][k].powi(2)).sqrt();
                if d > m { m = d; }
            }
            m.max(1e-9)
        } else {
            1.0
        };
        // Target max visual bending ~ 0.16 scene units at deform_amp = 1.0
        let visual_disp_scale = (0.16 / max_disp_m) * deform_amp;

        let mut verts = Vec::with_capacity(self.positions.len());
        for i in 0..self.positions.len() {
            let mut world_p = rot * (self.positions[i] * s) + center_scene;
            let world_n = (rot * self.normals[i]).normalize_or_zero();

            // Scene -> Physical coords [0..2, 0..1, 0..1]
            let px = world_p.x + 1.0;
            let py = world_p.z + 0.5;
            let pz = world_p.y + 0.5;

            if let (Some(f), Some((dx_c, dy_c, dz_c))) = (field, disp_ch) {
                let dx = f.sample_trilinear(dx_c, px, py, pz);
                let dy = f.sample_trilinear(dy_c, px, py, pz);
                let dz = f.sample_trilinear(dz_c, px, py, pz);
                // Physical (dx, dy, dz) -> Scene (X=dx, Y=dz, Z=dy)
                world_p += Vec3::new(dx, dz, dy) * visual_disp_scale;
            }

            let color = if let (Some(f), Some(ch)) = (field, scalar_channel) {
                let v = f.sample_trilinear(ch, px, py, pz);
                let t = ((v - sc_min) / sc_span).clamp(0.0, 1.0);
                colormap.sample(t)
            } else {
                self.base_colors[i]
            };

            verts.push(MeshVertex {
                pos: world_p.to_array(),
                normal: world_n.to_array(),
                color,
            });
        }
        verts
    }
}

#[allow(dead_code)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Colormap {
    Turbo,
    Inferno,
    RdBu,
    Material,
}

impl Colormap {
    pub fn sample(self, t_in: f32) -> [f32; 3] {
        let t = t_in.clamp(0.0, 1.0);
        match self {
            Colormap::Turbo => {
                let r = (0.135 + t * (4.615 + t * (-42.66 + t * (132.13 + t * (-152.94 + t * 59.28))))).clamp(0.0, 1.0);
                let g = (0.091 + t * (2.264 + t * (4.246 + t * (-22.97 + t * (24.08 - t * 7.55))))).clamp(0.0, 1.0);
                let b = (0.450 + t * (3.120 + t * (-13.15 + t * (17.25 + t * (-9.48 + t * 1.92))))).clamp(0.0, 1.0);
                [r, g, b]
            }
            Colormap::Inferno => {
                let r = (0.05 + t * (1.85 - t * 0.85)).clamp(0.0, 1.0);
                let g = (t * t * (1.35 - 0.35 * t)).clamp(0.0, 1.0);
                let b = (0.20 + t * (1.60 - t * 2.50 + t * t * 1.65)).clamp(0.0, 1.0);
                [r, g, b]
            }
            Colormap::RdBu => {
                let s = t * 2.0 - 1.0;
                if s >= 0.0 {
                    [0.92 + 0.08 * s, 0.92 - 0.78 * s, 0.94 - 0.80 * s]
                } else {
                    let a = -s;
                    [0.92 - 0.78 * a, 0.92 - 0.48 * a, 0.94 + 0.06 * a]
                }
            }
            Colormap::Material => [0.76, 0.80, 0.86],
        }
    }
}

/// Normalize raw positions/normals/indices into [-0.5, 0.5]^3 centered at origin + recompute smooth normals if missing.
fn finalize_canonical(
    name: String,
    mut positions: Vec<Vec3>,
    mut normals: Vec<Vec3>,
    mut colors: Vec<[f32; 3]>,
    indices: Vec<u32>,
    is_physical_primitive: bool,
) -> Result<CanonicalMesh, String> {
    if positions.is_empty() || indices.is_empty() {
        return Err("Maillage 3D vide".into());
    }

    if !is_physical_primitive {
        let mut mn = Vec3::splat(f32::INFINITY);
        let mut mx = Vec3::splat(f32::NEG_INFINITY);
        for &p in &positions {
            mn = mn.min(p);
            mx = mx.max(p);
        }
        let center = 0.5 * (mn + mx);
        let extent = (mx - mn).max_element().max(1e-5);
        let inv = 1.0 / extent;
        for p in &mut positions {
            *p = (*p - center) * inv;
        }
    }

    if normals.len() != positions.len() {
        normals = vec![Vec3::ZERO; positions.len()];
        for tri in indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 < positions.len() && i1 < positions.len() && i2 < positions.len() {
                let n = (positions[i1] - positions[i0]).cross(positions[i2] - positions[i0]);
                normals[i0] += n;
                normals[i1] += n;
                normals[i2] += n;
            }
        }
        for n in &mut normals {
            let l = n.length();
            *n = if l > 1e-8 { *n / l } else { Vec3::Y };
        }
    }

    if colors.len() != positions.len() {
        colors = vec![[0.74, 0.79, 0.86]; positions.len()];
    }

    Ok(CanonicalMesh {
        name,
        positions,
        normals,
        base_colors: colors,
        indices,
        is_physical_primitive,
    })
}

// ==================== NATIVE GLB / GLTF LOADER (WITH EXT_meshopt_compression!) ====================

pub fn load_glb_bytes(name: &str, bytes: &[u8]) -> Result<CanonicalMesh, String> {
    let glb = gltf::Glb::from_slice(bytes).map_err(|e| format!("GLB parse error: {e}"))?;
    let raw_json: serde_json::Value = serde_json::from_slice(&glb.json)
        .map_err(|e| format!("glTF raw JSON parse error: {e}"))?;
    let root: gltf::json::Root = serde_json::from_slice(&glb.json)
        .map_err(|e| format!("glTF JSON parse error: {e}"))?;
    let bin = glb.bin.ok_or_else(|| "GLB sans chunk binaire".to_string())?;
    decode_gltf_root(name, &root, &raw_json, &bin)
}

pub fn load_local_cad_file(path: &Path) -> Result<CanonicalMesh, String> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("custom_cad").to_string();
    match ext.as_str() {
        "glb" => {
            let bytes = std::fs::read(path).map_err(|e| format!("Lecture GLB: {e}"))?;
            load_glb_bytes(&name, &bytes)
        }
        "stl" => {
            let mut file = std::fs::File::open(path).map_err(|e| format!("Lecture STL: {e}"))?;
            let stl = stl_io::read_stl(&mut file).map_err(|e| format!("Parse STL: {e}"))?;
            let mut positions = Vec::with_capacity(stl.faces.len() * 3);
            let mut normals = Vec::with_capacity(stl.faces.len() * 3);
            let mut indices = Vec::with_capacity(stl.faces.len() * 3);
            for (fi, f) in stl.faces.iter().enumerate() {
                let n = Vec3::new(f.normal[0], f.normal[2], f.normal[1]).normalize_or_zero();
                for &vi in &f.vertices {
                    let v = stl.vertices[vi];
                    positions.push(Vec3::new(v[0], v[2], v[1])); // CAD Z-up -> Scene Y-up
                    normals.push(n);
                }
                let base = (fi * 3) as u32;
                indices.extend_from_slice(&[base, base + 1, base + 2]);
            }
            finalize_canonical(name, positions, normals, vec![], indices, false)
        }
        "obj" => {
            let (models, _) = tobj::load_obj(
                path,
                &tobj::LoadOptions { triangulate: true, single_index: true, ..Default::default() },
            )
            .map_err(|e| format!("Parse OBJ: {e}"))?;
            let mut positions = Vec::new();
            let mut indices = Vec::new();
            for m in models {
                let base = positions.len() as u32;
                for c in m.mesh.positions.chunks_exact(3) {
                    positions.push(Vec3::new(c[0], c[1], c[2]));
                }
                for idx in m.mesh.indices {
                    indices.push(base + idx);
                }
            }
            finalize_canonical(name, positions, vec![], vec![], indices, false)
        }
        _ => Err(format!("Format non supporté: .{ext} (utilisez .glb, .stl ou .obj)")),
    }
}

/// Decodes a glTF JSON root + BIN buffer, transparently decompressing EXT_meshopt_compression
/// (used by all 2,595 NVIDIA SimReady GLB assets!) and KHR_mesh_quantization.
fn decode_gltf_root(
    name: &str,
    root: &gltf::json::Root,
    raw_json: &serde_json::Value,
    bin: &[u8],
) -> Result<CanonicalMesh, String> {
    // 1. Pre-decode every bufferView (plain slice OR EXT_meshopt_compression)
    let raw_bvs = raw_json.get("bufferViews").and_then(|v| v.as_array());
    let mut decoded_views: Vec<Vec<u8>> = Vec::with_capacity(root.buffer_views.len());
    let mut view_strides: Vec<Option<usize>> = Vec::with_capacity(root.buffer_views.len());
    for (bv_i, bv) in root.buffer_views.iter().enumerate() {
        let mut meshopt_done = false;
        let mut eff_stride = bv.byte_stride.map(|s| s.0);
        let mo_opt = raw_bvs
            .and_then(|arr| arr.get(bv_i))
            .and_then(|v| v.get("extensions"))
            .and_then(|e| e.get("EXT_meshopt_compression"));
        if let Some(mo) = mo_opt {
                let byte_offset = mo.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let byte_length = mo.get("byteLength").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let byte_stride = mo.get("byteStride").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let count = mo.get("count").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let mode = mo.get("mode").and_then(|v| v.as_str()).unwrap_or("");
                let filter = mo.get("filter").and_then(|v| v.as_str()).unwrap_or("NONE");
                if byte_stride > 0 && eff_stride.is_none() {
                    eff_stride = Some(byte_stride);
                }

                if byte_offset + byte_length <= bin.len() && count > 0 && byte_stride > 0 {
                    let src = &bin[byte_offset..byte_offset + byte_length];
                    let mut dst = vec![0u8; count * byte_stride];
                    let rc = unsafe {
                        match mode {
                            "ATTRIBUTES" => {
                                let _ = filter;
                                meshopt::ffi::meshopt_decodeVertexBuffer(
                                    dst.as_mut_ptr() as *mut std::ffi::c_void,
                                    count,
                                    byte_stride,
                                    src.as_ptr(),
                                    src.len(),
                                )
                            }
                            "TRIANGLES" => meshopt::ffi::meshopt_decodeIndexBuffer(
                                dst.as_mut_ptr() as *mut std::ffi::c_void,
                                count,
                                byte_stride,
                                src.as_ptr(),
                                src.len(),
                            ),
                            "INDICES" => meshopt::ffi::meshopt_decodeIndexSequence(
                                dst.as_mut_ptr() as *mut std::ffi::c_void,
                                count,
                                byte_stride,
                                src.as_ptr(),
                                src.len(),
                            ),
                            _ => -1,
                        }
                    };
                    if rc == 0 {
                        decoded_views.push(dst);
                        meshopt_done = true;
                    } else {
                        return Err(format!(
                            "EXT_meshopt_compression decode failed (bv={bv_i}, mode={mode}, rc={rc})"
                        ));
                    }
                }
        }
        if !meshopt_done {
            let off = bv.byte_offset.map(|o| o.0 as usize).unwrap_or(0);
            let len = bv.byte_length.0 as usize;
            if off + len <= bin.len() {
                decoded_views.push(bin[off..off + len].to_vec());
            } else {
                decoded_views.push(Vec::new());
            }
        }
        view_strides.push(eff_stride);
    }

    // 2. Traverse scene node hierarchy to accumulate world transforms
    let mut mesh_instances: Vec<(usize, Mat4)> = Vec::new();
    let mut visited = vec![false; root.nodes.len()];
    let scene_roots: Vec<usize> = if let Some(sc) = root.scenes.first() {
        sc.nodes.iter().map(|n| n.value()).collect()
    } else {
        (0..root.nodes.len()).collect()
    };

    fn walk_node(
        root: &gltf::json::Root,
        node_idx: usize,
        parent_mat: Mat4,
        out: &mut Vec<(usize, Mat4)>,
        visited: &mut [bool],
    ) {
        if node_idx >= root.nodes.len() || visited[node_idx] {
            return;
        }
        visited[node_idx] = true;
        let node = &root.nodes[node_idx];
        let local = if let Some(m) = node.matrix {
            Mat4::from_cols_array(&m)
        } else {
            let t = node.translation.map(Vec3::from_array).unwrap_or(Vec3::ZERO);
            let r = node.rotation.map(|q| Quat::from_array(q.0)).unwrap_or(Quat::IDENTITY);
            let s = node.scale.map(Vec3::from_array).unwrap_or(Vec3::ONE);
            Mat4::from_scale_rotation_translation(s, r, t)
        };
        let world = parent_mat * local;
        if let Some(mi) = node.mesh {
            out.push((mi.value(), world));
        }
        if let Some(children) = &node.children {
            for c in children {
                walk_node(root, c.value(), world, out, visited);
            }
        }
    }

    for r_idx in scene_roots {
        walk_node(root, r_idx, Mat4::IDENTITY, &mut mesh_instances, &mut visited);
    }

    // 3. Extract positions, base material colors & indices (handling KHR_mesh_quantization!)
    let mut positions = Vec::new();
    let mut base_colors = Vec::new();
    let mut indices = Vec::new();

    for (mesh_idx, world) in mesh_instances {
        let Some(mesh) = root.meshes.get(mesh_idx) else { continue };
        for prim in &mesh.primitives {
            let Some(pos_acc_idx) = prim.attributes.get(&gltf::json::validation::Checked::Valid(gltf::Semantic::Positions)) else {
                continue;
            };
            let Some(pos_verts) = read_vec3_accessor(root, &decoded_views, &view_strides, pos_acc_idx.value()) else {
                continue;
            };
            let mat_color = prim.material
                .and_then(|mi| root.materials.get(mi.value()))
                .map(|m| {
                    let f = m.pbr_metallic_roughness.base_color_factor.0;
                    [f[0], f[1], f[2]]
                })
                .unwrap_or([0.75, 0.80, 0.87]);

            let base_v = positions.len() as u32;
            for p in &pos_verts {
                positions.push(world.transform_point3(*p));
                base_colors.push(mat_color);
            }

            let flip_winding = world.determinant() < 0.0;
            if let Some(ind_acc) = prim.indices {
                if let Some(inds) = read_indices_accessor(root, &decoded_views, ind_acc.value()) {
                    for tri in inds.chunks_exact(3) {
                        let (a, b, c) = (tri[0], tri[1], tri[2]);
                        if (a as usize) < pos_verts.len() && (b as usize) < pos_verts.len() && (c as usize) < pos_verts.len() {
                            if flip_winding {
                                indices.extend_from_slice(&[base_v + a, base_v + c, base_v + b]);
                            } else {
                                indices.extend_from_slice(&[base_v + a, base_v + b, base_v + c]);
                            }
                        }
                    }
                }
            } else {
                for tri in (0..pos_verts.len() as u32).collect::<Vec<_>>().chunks_exact(3) {
                    if flip_winding {
                        indices.extend_from_slice(&[base_v + tri[0], base_v + tri[2], base_v + tri[1]]);
                    } else {
                        indices.extend_from_slice(&[base_v + tri[0], base_v + tri[1], base_v + tri[2]]);
                    }
                }
            }
        }
    }

    // Keep 100% of triangles intact (NEVER skip triangles, which creates visual holes!).
    // DirectX 12 / Vulkan on modern GPUs renders 400k+ triangles effortlessly at 144 FPS.
    finalize_canonical(name.to_string(), positions, vec![], base_colors, indices, false)
}

fn read_vec3_accessor(
    root: &gltf::json::Root,
    views: &[Vec<u8>],
    strides: &[Option<usize>],
    acc_idx: usize,
) -> Option<Vec<Vec3>> {
    let acc = root.accessors.get(acc_idx)?;
    let bv_idx = acc.buffer_view?.value();
    let _bv = root.buffer_views.get(bv_idx)?;
    let data = views.get(bv_idx)?;
    let count = acc.count.0 as usize;
    let offset = acc.byte_offset.map(|o| o.0 as usize).unwrap_or(0);
    let comp_type = match acc.component_type {
        gltf::json::validation::Checked::Valid(ct) => ct.0,
        _ => return None,
    };
    let normalized = acc.normalized;

    let elem_size = match comp_type {
        gltf::json::accessor::ComponentType::F32 => 4,
        gltf::json::accessor::ComponentType::I16 | gltf::json::accessor::ComponentType::U16 => 2,
        gltf::json::accessor::ComponentType::I8 | gltf::json::accessor::ComponentType::U8 => 1,
        _ => return None,
    };
    let stride = strides.get(bv_idx).and_then(|s| *s).unwrap_or(elem_size * 3);
    let mut out = Vec::with_capacity(count);

    for i in 0..count {
        let p = offset + i * stride;
        if p + elem_size * 3 > data.len() {
            break;
        }
        let mut v = [0.0f32; 3];
        for c in 0..3 {
            let cp = p + c * elem_size;
            v[c] = match comp_type {
                gltf::json::accessor::ComponentType::F32 => f32::from_le_bytes([data[cp], data[cp+1], data[cp+2], data[cp+3]]),
                gltf::json::accessor::ComponentType::I16 => {
                    let x = i16::from_le_bytes([data[cp], data[cp+1]]) as f32;
                    if normalized { (x / 32767.0).max(-1.0) } else { x }
                }
                gltf::json::accessor::ComponentType::U16 => {
                    let x = u16::from_le_bytes([data[cp], data[cp+1]]) as f32;
                    if normalized { x / 65535.0 } else { x }
                }
                gltf::json::accessor::ComponentType::I8 => {
                    let x = (data[cp] as i8) as f32;
                    if normalized { (x / 127.0).max(-1.0) } else { x }
                }
                gltf::json::accessor::ComponentType::U8 => {
                    let x = data[cp] as f32;
                    if normalized { x / 255.0 } else { x }
                }
                _ => 0.0,
            };
        }
        out.push(Vec3::from_array(v));
    }
    Some(out)
}

fn read_indices_accessor(root: &gltf::json::Root, views: &[Vec<u8>], acc_idx: usize) -> Option<Vec<u32>> {
    let acc = root.accessors.get(acc_idx)?;
    let bv_idx = acc.buffer_view?.value();
    let bv = root.buffer_views.get(bv_idx)?;
    let data = views.get(bv_idx)?;
    let count = acc.count.0 as usize;
    let offset = acc.byte_offset.map(|o| o.0 as usize).unwrap_or(0);
    let comp_type = match acc.component_type {
        gltf::json::validation::Checked::Valid(ct) => ct.0,
        _ => return None,
    };
    let elem_size = match comp_type {
        gltf::json::accessor::ComponentType::U32 => 4,
        gltf::json::accessor::ComponentType::U16 => 2,
        gltf::json::accessor::ComponentType::U8 => 1,
        _ => return None,
    };
    let stride = bv.byte_stride.map(|s| s.0).unwrap_or(elem_size);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let p = offset + i * stride;
        if p + elem_size > data.len() {
            break;
        }
        let idx = match comp_type {
            gltf::json::accessor::ComponentType::U32 => u32::from_le_bytes([data[p], data[p+1], data[p+2], data[p+3]]),
            gltf::json::accessor::ComponentType::U16 => u16::from_le_bytes([data[p], data[p+1]]) as u32,
            gltf::json::accessor::ComponentType::U8 => data[p] as u32,
            _ => 0,
        };
        out.push(idx);
    }
    Some(out)
}

// ==================== PROCEDURAL ENGINEERING PRIMITIVES ====================

/// Build finely tessellated procedural 3D meshes (high vertex density so structural bending looks silky smooth!).
pub fn make_procedural_mesh(shape: &str) -> CanonicalMesh {
    match shape {
        "beam" => make_subdivided_box("Poutre Encastrée (Beam)", Vec3::new(0.58, 0.13, 0.13), 24, 8, 8),
        "plate" => make_subdivided_box("Plaque Structurelle", Vec3::new(0.50, 0.07, 0.34), 22, 6, 16),
        "bracket" => make_l_bracket(),
        "heatsink" => make_heatsink(),
        "cylinder" => make_cylinder("Cylindre", 0.15, 0.40, 36, 16),
        "sphere" => make_ellipsoid("Sphère", Vec3::splat(0.17), 32, 20),
        _ => make_ellipsoid("Hydrofoil / Profil", Vec3::new(0.27, 0.145, 0.125), 36, 22),
    }
}

fn append_subdivided_box(
    positions: &mut Vec<Vec3>,
    indices: &mut Vec<u32>,
    center: Vec3,
    half: Vec3,
    nx: usize,
    ny: usize,
    nz: usize,
) {
    let faces = [
        (Vec3::X, Vec3::Y, Vec3::Z, nx, ny, nz),
        (-Vec3::X, Vec3::Y, -Vec3::Z, nx, ny, nz),
        (Vec3::Y, Vec3::X, -Vec3::Z, ny, nx, nz),
        (-Vec3::Y, Vec3::X, Vec3::Z, ny, nx, nz),
        (Vec3::Z, Vec3::X, Vec3::Y, nz, nx, ny),
        (-Vec3::Z, -Vec3::X, Vec3::Y, nz, nx, ny),
    ];
    for (axis_n, axis_u, axis_v, _dn, su, sv) in faces {
        let base = positions.len() as u32;
        for j in 0..=sv {
            let fv = (j as f32 / sv as f32) * 2.0 - 1.0;
            for i in 0..=su {
                let fu = (i as f32 / su as f32) * 2.0 - 1.0;
                let local = axis_n + axis_u * fu + axis_v * fv;
                positions.push(center + local * half);
            }
        }
        let row = (su + 1) as u32;
        for j in 0..sv as u32 {
            for i in 0..su as u32 {
                let a = base + j * row + i;
                let b = a + 1;
                let c = a + row;
                let d = c + 1;
                indices.extend_from_slice(&[a, b, d, a, d, c]);
            }
        }
    }
}

fn make_subdivided_box(name: &str, half_scene: Vec3, nx: usize, ny: usize, nz: usize) -> CanonicalMesh {
    let mut pos = Vec::new();
    let mut ind = Vec::new();
    append_subdivided_box(&mut pos, &mut ind, Vec3::ZERO, half_scene, nx, ny, nz);
    finalize_canonical(name.into(), pos, vec![], vec![], ind, true).unwrap()
}

fn make_l_bracket() -> CanonicalMesh {
    let mut pos = Vec::new();
    let mut ind = Vec::new();
    append_subdivided_box(&mut pos, &mut ind, Vec3::new(-0.18, 0.0, 0.0), Vec3::new(0.28, 0.12, 0.16), 14, 6, 8);
    append_subdivided_box(&mut pos, &mut ind, Vec3::new(0.12, 0.14, 0.0), Vec3::new(0.12, 0.24, 0.16), 8, 12, 8);
    finalize_canonical("Équerre Mécanique (Bracket)".into(), pos, vec![], vec![], ind, true).unwrap()
}

fn make_heatsink() -> CanonicalMesh {
    let mut pos = Vec::new();
    let mut ind = Vec::new();
    append_subdivided_box(&mut pos, &mut ind, Vec3::new(0.0, -0.12, 0.0), Vec3::new(0.34, 0.08, 0.28), 14, 4, 12);
    for off in [-0.20f32, -0.10, 0.0, 0.10, 0.20] {
        append_subdivided_box(&mut pos, &mut ind, Vec3::new(0.0, 0.06, off), Vec3::new(0.32, 0.16, 0.025), 14, 8, 2);
    }
    finalize_canonical("Dissipateur Thermique (Heatsink)".into(), pos, vec![], vec![], ind, true).unwrap()
}

fn make_ellipsoid(name: &str, radii_scene: Vec3, seg_u: usize, seg_v: usize) -> CanonicalMesh {
    let mut pos = Vec::new();
    let mut ind = Vec::new();
    for j in 0..=seg_v {
        let theta = std::f32::consts::PI * (j as f32 / seg_v as f32);
        let st = theta.sin();
        let ct = theta.cos();
        for i in 0..=seg_u {
            let phi = 2.0 * std::f32::consts::PI * (i as f32 / seg_u as f32);
            pos.push(Vec3::new(
                radii_scene.x * st * phi.cos(),
                radii_scene.y * ct,
                radii_scene.z * st * phi.sin(),
            ));
        }
    }
    let row = (seg_u + 1) as u32;
    for j in 0..seg_v as u32 {
        for i in 0..seg_u as u32 {
            let a = j * row + i;
            let b = a + 1;
            let c = a + row;
            let d = c + 1;
            ind.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    finalize_canonical(name.into(), pos, vec![], vec![], ind, true).unwrap()
}

fn make_cylinder(name: &str, r: f32, half_h: f32, segs: usize, rings: usize) -> CanonicalMesh {
    let mut pos = Vec::new();
    let mut ind = Vec::new();
    for j in 0..=rings {
        let y = -half_h + 2.0 * half_h * (j as f32 / rings as f32);
        for i in 0..=segs {
            let phi = 2.0 * std::f32::consts::PI * (i as f32 / segs as f32);
            pos.push(Vec3::new(r * phi.cos(), y, r * phi.sin()));
        }
    }
    let row = (segs + 1) as u32;
    for j in 0..rings as u32 {
        for i in 0..segs as u32 {
            let a = j * row + i;
            let b = a + 1;
            let c = a + row;
            let d = c + 1;
            ind.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }
    // Top & bottom caps
    for &(y, flip) in &[(half_h, false), (-half_h, true)] {
        let center_idx = pos.len() as u32;
        pos.push(Vec3::new(0.0, y, 0.0));
        let ring_start = pos.len() as u32;
        for i in 0..=segs {
            let phi = 2.0 * std::f32::consts::PI * (i as f32 / segs as f32);
            pos.push(Vec3::new(r * phi.cos(), y, r * phi.sin()));
        }
        for i in 0..segs as u32 {
            if flip {
                ind.extend_from_slice(&[center_idx, ring_start + i, ring_start + i + 1]);
            } else {
                ind.extend_from_slice(&[center_idx, ring_start + i + 1, ring_start + i]);
            }
        }
    }
    finalize_canonical(name.into(), pos, vec![], vec![], ind, true).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decode_all_simready_glbs() {
        let dir = Path::new(r"C:\Users\tomma\Documents\physforge\assets\models");
        let mut count = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let p = entry.unwrap().path();
            if p.extension().and_then(|e| e.to_str()) != Some("glb") {
                continue;
            }
            let bytes = std::fs::read(&p).unwrap();
            let mesh = load_glb_bytes(p.file_stem().unwrap().to_str().unwrap(), &bytes)
                .unwrap_or_else(|e| panic!("Failed {:?}: {e}", p.file_name()));
            // Check edge lengths: a corrupted index/vertex buffer creates huge cross-mesh spike edges (>0.5)!
            let mut long_edges = 0usize;
            let tri_n = mesh.indices.len() / 3;
            for t in 0..tri_n {
                let a = mesh.positions[mesh.indices[t * 3] as usize];
                let b = mesh.positions[mesh.indices[t * 3 + 1] as usize];
                let c = mesh.positions[mesh.indices[t * 3 + 2] as usize];
                assert!(a.is_finite() && b.is_finite() && c.is_finite());
                let max_e = (b - a).length().max((c - b).length()).max((a - c).length());
                if max_e > 0.35 {
                    long_edges += 1;
                }
            }
            println!(
                "GLB {:40} | verts={:7} | tris={:7} | long_edges(>0.35)={:5} ({:.2}%)",
                mesh.name,
                mesh.positions.len(),
                tri_n,
                long_edges,
                (long_edges as f64 / tri_n.max(1) as f64) * 100.0
            );
            count += 1;
        }
        assert!(count >= 8, "Expected at least 8 SimReady GLBs");
    }
}
