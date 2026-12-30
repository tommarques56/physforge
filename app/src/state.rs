//! Application State for PhysForge CAE Desktop Workbench.

use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use crate::mesh_loader::{make_procedural_mesh, CanonicalMesh, Colormap};
use crate::protocol::{
    CuratedAsset, CustomSolverManifest, DecodedField, DuelResult, EngineBridge, EngineCommand,
    EquationPreset, HealthInfo, SimReadyItem, TrainerStatus,
};
use crate::viewport_3d::{LineVertex, OrbitCamera, ViewportShared};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PhysicsMode {
    Wind,
    Water,
    Thermal,
    Structural,
    FsiCoupled,
    Custom,
}

impl PhysicsMode {
    pub fn label(self) -> &'static str {
        match self {
            PhysicsMode::Wind => "Vent / Aéro (NS 3D)",
            PhysicsMode::Water => "Eau / Hydro (NS 3D)",
            PhysicsMode::Thermal => "Thermique 3D (T + Flux)",
            PhysicsMode::Structural => "Structure 3D (Flexion / Von Mises)",
            PhysicsMode::FsiCoupled => "Couplage FSI + Thermique (3-en-1)",
            PhysicsMode::Custom => "Solveur Custom (Equation Studio)",
        }
    }

    pub fn api_str<'a>(self, custom_id: &'a str) -> String {
        match self {
            PhysicsMode::Wind => "wind".into(),
            PhysicsMode::Water => "water".into(),
            PhysicsMode::Thermal => "thermal".into(),
            PhysicsMode::Structural => "structural".into(),
            PhysicsMode::FsiCoupled => "fsi_coupled".into(),
            PhysicsMode::Custom => format!("custom:{custom_id}"),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RibbonTab {
    Model,
    Simulation,
    Results,
    EquationStudio,
    Benchmark,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TreeNode {
    Geometry,
    Transform,
    Fluid,
    Structural,
    Thermal,
    Display,
    BatchGpu,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SliceAxis {
    Z, // Horizontal XY plane
    Y, // Vertical XZ plane
    X, // Cross-section YZ plane
}

pub struct EquationEditorState {
    pub solver_id: String,
    pub name: String,
    pub equation: String,
    pub params_json: String,
    pub bc: String,
    pub strategy: String, // "hybrid" | "pure_pinn" | "both"
    pub epochs: u32,
    pub n_samples: u32,
    pub validation_msg: String,
    pub validation_ok: bool,
}

impl Default for EquationEditorState {
    fn default() -> Self {
        Self {
            solver_id: "advection_diffusion_v1".into(),
            name: "Advection-Diffusion 3D Custom".into(),
            equation: "-k * laplacian(u) + vx * dx(u) - q * solid".into(),
            params_json: r#"{"k": [0.05, 0.35], "vx": [0.2, 2.0], "q": [0.5, 2.5]}"#.into(),
            bc: "zero_walls".into(),
            strategy: "hybrid".into(),
            epochs: 40,
            n_samples: 40,
            validation_msg: "Prêt à compiler l'EDP via SymPy -> PyTorch GPU".into(),
            validation_ok: true,
        }
    }
}

pub struct PhysForgeState {
    pub bridge: EngineBridge,
    pub engine_url: String,
    pub connected: bool,
    pub gpu_name: String,
    pub status_banner: String,
    pub health: Option<HealthInfo>,

    // SolidWorks Enterprise UI Navigation
    pub ribbon_tab: RibbonTab,
    pub selected_node: TreeNode,
    pub show_server_popup: bool,

    // 3D Viewport & Camera
    pub camera: OrbitCamera,
    pub vp_shared: Arc<Mutex<ViewportShared>>,
    pub active_mesh: CanonicalMesh,
    pub mesh_cache: HashMap<String, CanonicalMesh>,
    pub curated_assets: Vec<CuratedAsset>,
    pub simready_query: String,
    pub simready_results: Vec<SimReadyItem>,
    pub show_wireframe: bool,

    // Geometry transform
    pub shape_id: String,
    pub cx: f32,
    pub cy: f32,
    pub cz: f32,
    pub scale: f32,
    pub yaw_deg: f32,
    pub pitch_deg: f32,

    // Multiphysics parameters
    pub mode: PhysicsMode,
    pub superres: bool,
    pub batch_size: usize,

    // Fluid params
    pub v_in: f32,
    pub re: f32,

    // Thermal params
    pub k_ratio: f32,
    pub peclet: f32,
    pub heat_power: f32,
    pub t_ambient_c: f32,

    // Structural params
    pub material: String,
    pub e_gpa: f32,
    pub nu: f32,
    pub yield_mpa: f32,
    pub clamp_mode: String,
    pub force_x_n: f32,
    pub force_y_n: f32,
    pub force_z_n: f32,
    pub enable_deform: bool,
    pub deform_amp: f32,

    // Visualization controls
    pub surface_field_idx: usize, // 0 = Material, 1.. = field channel
    pub slice_visible: bool,
    pub slice_axis: SliceAxis,
    pub slice_pos: f32,
    pub slice_opacity: f32,
    pub slice_field_idx: usize,
    pub colormap: Colormap,

    // GPU Particle controls
    pub particles_enabled: bool,
    pub particle_count: u32,
    pub particle_speed: f32,
    pub streak_len: f32,

    // Latest decoded field & GPU batch playback
    pub current_field: Option<DecodedField>,
    pub in_flight: bool,
    pub dirty_solve: bool,
    pub sweep_frames: Vec<DecodedField>,
    pub sweep_playing: bool,
    pub sweep_idx: usize,
    pub sweep_accum: f32,
    pub auto_batch_anim: bool,
    pub anim_queue: VecDeque<DecodedField>,
    pub anim_phase: f32,

    // Equation Studio & Custom Solvers
    pub eq_editor: EquationEditorState,
    pub eq_presets: Vec<EquationPreset>,
    pub custom_solvers: Vec<CustomSolverManifest>,
    pub selected_custom_id: String,
    pub custom_param_values: HashMap<String, f32>,

    // Live Trainer & Benchmark Duel
    pub trainer: TrainerStatus,
    pub last_trainer_poll: f64,
    pub duel_running: bool,
    pub duel_history: Vec<DuelResult>,
}

impl PhysForgeState {
    pub fn new(engine_url: String) -> Self {
        let bridge = EngineBridge::spawn(engine_url.clone());
        bridge.send(EngineCommand::Health);
        bridge.send(EngineCommand::CuratedAssets);

        let default_mesh = make_procedural_mesh("beam");
        let vp_shared = Arc::new(Mutex::new(ViewportShared {
            slice_visible: true,
            slice_opacity: 0.55,
            particles_enabled: true,
            particle_count: 40_000,
            particle_speed: 1.0,
            streak_len: 1.0,
            ..Default::default()
        }));

        let s = Self {
            bridge,
            engine_url,
            connected: false,
            gpu_name: "Connexion Compute Engine...".into(),
            status_banner: "Connexion au moteur multiphysique PyTorch ROCm (127.0.0.1:8766)...".into(),
            health: None,
            ribbon_tab: RibbonTab::Simulation,
            selected_node: TreeNode::Geometry,
            show_server_popup: false,
            camera: OrbitCamera::default(),
            vp_shared,
            active_mesh: default_mesh,
            mesh_cache: HashMap::new(),
            curated_assets: Vec::new(),
            simready_query: String::new(),
            simready_results: Vec::new(),
            show_wireframe: false,
            shape_id: "beam".into(),
            cx: 0.85,
            cy: 0.50,
            cz: 0.50,
            scale: 1.0,
            yaw_deg: 0.0,
            pitch_deg: 0.0,
            mode: PhysicsMode::FsiCoupled,
            superres: false,
            batch_size: 16,
            v_in: 30.0,
            re: 150.0,
            k_ratio: 5.0,
            peclet: 28.0,
            heat_power: 1.8,
            t_ambient_c: 20.0,
            material: "aluminum".into(),
            e_gpa: 69.0,
            nu: 0.33,
            yield_mpa: 276.0,
            clamp_mode: "left_x".into(),
            force_x_n: 0.0,
            force_y_n: 0.0,
            force_z_n: -4500.0,
            enable_deform: true,
            deform_amp: 1.0,
            surface_field_idx: 1, // Auto-select primary physical scalar on mesh!
            slice_visible: true,
            slice_axis: SliceAxis::Z,
            slice_pos: 0.50,
            slice_opacity: 0.52,
            slice_field_idx: 0,
            colormap: Colormap::Turbo,
            particles_enabled: true,
            particle_count: 40_000,
            particle_speed: 1.0,
            streak_len: 1.0,
            current_field: None,
            in_flight: false,
            dirty_solve: false,
            sweep_frames: Vec::new(),
            sweep_playing: false,
            sweep_idx: 0,
            sweep_accum: 0.0,
            auto_batch_anim: false,
            anim_queue: VecDeque::new(),
            anim_phase: 0.0,
            eq_editor: EquationEditorState::default(),
            eq_presets: Vec::new(),
            custom_solvers: Vec::new(),
            selected_custom_id: String::new(),
            custom_param_values: HashMap::new(),
            trainer: TrainerStatus::default(),
            last_trainer_poll: 0.0,
            duel_running: false,
            duel_history: Vec::new(),
        };
        s.rebuild_mesh_gpu();
        s
    }

    pub fn build_single_payload(&self, yaw_override: Option<f32>, cx_o: Option<f32>, cy_o: Option<f32>, cz_o: Option<f32>) -> Value {
        let mut custom_map = serde_json::Map::new();
        for (k, v) in &self.custom_param_values {
            custom_map.insert(k.clone(), json!(v));
        }
        json!({
            "mode": self.mode.api_str(&self.selected_custom_id),
            "shape": self.shape_id,
            "cx": cx_o.unwrap_or(self.cx),
            "cy": cy_o.unwrap_or(self.cy),
            "cz": cz_o.unwrap_or(self.cz),
            "scale": self.scale,
            "yaw": yaw_override.unwrap_or_else(|| self.yaw_deg.to_radians()),
            "pitch": self.pitch_deg.to_radians(),
            "superres": self.superres,
            "v_in": self.v_in,
            "re": self.re,
            "k_ratio": self.k_ratio,
            "peclet": self.peclet,
            "heat_power": self.heat_power,
            "t_ambient_c": self.t_ambient_c,
            "material": self.material,
            "E_gpa": self.e_gpa,
            "nu": self.nu,
            "yield_mpa": self.yield_mpa,
            "clamp_mode": self.clamp_mode,
            "force_x_n": self.force_x_n,
            "force_y_n": self.force_y_n,
            "force_z_n": self.force_z_n,
            "custom_params": Value::Object(custom_map),
        })
    }

    pub fn request_solve(&mut self) {
        if !self.connected {
            return;
        }
        if self.in_flight {
            self.dirty_solve = true;
            return;
        }
        self.in_flight = true;
        let payload = self.build_single_payload(None, None, None, None);
        self.bridge.send(EngineCommand::Solve { payload, is_sweep: false });
    }

    pub fn run_gpu_sweep_360(&mut self) {
        self.auto_batch_anim = false;
        self.anim_queue.clear();
        self.sweep_playing = false;
        let b = if self.superres { self.batch_size.min(8) } else { self.batch_size };
        let mut frames = Vec::with_capacity(b);
        for i in 0..b {
            let angle = -std::f32::consts::PI + 2.0 * std::f32::consts::PI * (i as f32 / b as f32);
            frames.push(self.build_single_payload(Some(angle), None, None, None));
        }
        self.in_flight = true;
        self.status_banner = format!("Exécution Batch GPU ×{b} (Sweep 360° multiphysique)...");
        self.bridge.send(EngineCommand::Solve {
            payload: json!({ "frames": frames }),
            is_sweep: true,
        });
    }

    pub fn request_auto_anim_batch(&mut self) {
        if self.in_flight || !self.connected {
            return;
        }
        let b = if self.superres { self.batch_size.min(8) } else { self.batch_size };
        let mut frames = Vec::with_capacity(b);
        for _ in 0..b {
            self.anim_phase += 0.09;
            let cx = 0.85 + 0.18 * (self.anim_phase * 0.75).sin();
            let cy = 0.50 + 0.16 * (self.anim_phase * 1.2).sin();
            let cz = 0.50 + 0.12 * (self.anim_phase * 0.9).cos();
            let yaw = 0.55 * (self.anim_phase * 1.1).cos();
            frames.push(self.build_single_payload(Some(yaw), Some(cx), Some(cy), Some(cz)));
        }
        self.in_flight = true;
        self.bridge.send(EngineCommand::Solve {
            payload: json!({ "frames": frames }),
            is_sweep: false,
        });
    }

    pub fn select_procedural_shape(&mut self, shape: &str) {
        self.shape_id = shape.to_string();
        self.active_mesh = make_procedural_mesh(shape);
        self.sweep_playing = false;
        self.rebuild_mesh_gpu();
        self.request_solve();
    }

    pub fn select_simready_asset(&mut self, asset_id: &str) {
        self.sweep_playing = false;
        if let Some(m) = self.mesh_cache.get(asset_id).cloned() {
            self.active_mesh = m;
            self.shape_id = format!("mesh:{asset_id}");
            self.rebuild_mesh_gpu();
            self.request_solve();
        } else {
            self.status_banner = format!("Téléchargement 3D NVIDIA SimReady: {asset_id}...");
            self.bridge.send(EngineCommand::DownloadGlb(asset_id.to_string()));
        }
    }

    /// Resolve which channel index is painted onto the 3D CAD surface based on mode & user choice.
    pub fn active_surface_channel(&self, f: &DecodedField) -> Option<usize> {
        if self.surface_field_idx == 0 {
            return None; // Original material color
        }
        let preferred = match self.mode {
            PhysicsMode::Structural => ["von_mises_mpa", "disp_mm"],
            PhysicsMode::Thermal => ["temperature_c", "heat_flux"],
            PhysicsMode::FsiCoupled => ["von_mises_mpa", "temperature_c"],
            PhysicsMode::Wind | PhysicsMode::Water => ["pressure_pa", "ux"],
            PhysicsMode::Custom => ["custom_u", "custom_u"],
        };
        let target_idx = self.surface_field_idx - 1;
        if target_idx < preferred.len() {
            if let Some(c) = f.channel_index(preferred[target_idx]) {
                return Some(c);
            }
        }
        f.channel_index("von_mises_mpa")
            .or_else(|| f.channel_index("temperature_c"))
            .or_else(|| f.channel_index("pressure_pa"))
            .or_else(|| f.channel_index("custom_u"))
    }

    pub fn active_slice_channel(&self, f: &DecodedField) -> usize {
        let candidates: &[&str] = match self.mode {
            PhysicsMode::Wind | PhysicsMode::Water => &["pressure_pa", "ux"],
            PhysicsMode::Thermal => &["temperature_c", "heat_flux", "ux"],
            PhysicsMode::Structural => &["von_mises_mpa", "disp_mm"],
            PhysicsMode::FsiCoupled => &["pressure_pa", "temperature_c", "von_mises_mpa", "ux"],
            PhysicsMode::Custom => &["custom_u"],
        };
        let name = candidates.get(self.slice_field_idx % candidates.len()).copied().unwrap_or("pressure_pa");
        f.channel_index(name).unwrap_or(0)
    }

    pub fn rebuild_mesh_gpu(&self) {
        let field_ref = self.current_field.as_ref();
        let sc_ch = field_ref.and_then(|f| self.active_surface_channel(f));
        let cmap = match self.mode {
            PhysicsMode::Thermal => Colormap::Inferno,
            PhysicsMode::Wind | PhysicsMode::Water => {
                if sc_ch.and_then(|c| field_ref.and_then(|f| f.channel_names.get(c))) == Some(&"pressure_pa".to_string()) {
                    Colormap::RdBu
                } else {
                    self.colormap
                }
            }
            _ => self.colormap,
        };
        let deform_active = self.enable_deform && matches!(self.mode, PhysicsMode::Structural | PhysicsMode::FsiCoupled);
        let verts = self.active_mesh.build_render_vertices(
            self.cx,
            self.cy,
            self.cz,
            self.scale,
            self.yaw_deg.to_radians(),
            self.pitch_deg.to_radians(),
            field_ref,
            sc_ch,
            cmap,
            self.deform_amp,
            deform_active,
        );

        // Build force vector indicator arrow in Structural / FSI modes
        let mut extra_lines = Vec::new();
        if matches!(self.mode, PhysicsMode::Structural | PhysicsMode::FsiCoupled) {
            let f_vec = glam::Vec3::new(self.force_x_n, self.force_z_n, self.force_y_n);
            if f_vec.length() > 1.0 {
                let dir = f_vec.normalize();
                let tip = glam::Vec3::new(self.cx - 1.0 + 0.18 * self.scale, self.cz - 0.5, self.cy - 0.5);
                let tail = tip - dir * 0.28;
                let col = [1.0, 0.35, 0.15, 0.95];
                extra_lines.push(LineVertex { pos: tail.to_array(), _pad: 0.0, color: col });
                extra_lines.push(LineVertex { pos: tip.to_array(), _pad: 0.0, color: col });
                let side = dir.cross(glam::Vec3::Y).normalize_or_zero();
                let side = if side.length() < 0.1 { dir.cross(glam::Vec3::X).normalize() } else { side };
                let head_base = tip - dir * 0.06;
                extra_lines.push(LineVertex { pos: (head_base + side * 0.035).to_array(), _pad: 0.0, color: col });
                extra_lines.push(LineVertex { pos: tip.to_array(), _pad: 0.0, color: col });
                extra_lines.push(LineVertex { pos: (head_base - side * 0.035).to_array(), _pad: 0.0, color: col });
                extra_lines.push(LineVertex { pos: tip.to_array(), _pad: 0.0, color: col });
            }
        }

        let mut sh = self.vp_shared.lock().unwrap();
        sh.mesh_verts = verts;
        sh.mesh_indices = self.active_mesh.indices.clone();
        sh.mesh_dirty = true;
        sh.show_wireframe = self.show_wireframe;
        sh.extra_lines = extra_lines;
        sh.extra_lines_dirty = true;
    }

    pub fn rebuild_slice_gpu(&self) {
        let mut sh = self.vp_shared.lock().unwrap();
        sh.slice_visible = self.slice_visible;
        sh.slice_opacity = self.slice_opacity;
        let Some(f) = self.current_field.as_ref() else {
            return;
        };
        if !self.slice_visible {
            return;
        }
        let ch_idx = self.active_slice_channel(f);
        let ch_name = f.channel_names.get(ch_idx).map(|s| s.as_str()).unwrap_or("");
        let (mn, mx) = f.channel_minmax(ch_idx);
        let span = (mx - mn).max(1e-6);
        let cmap = if ch_name == "temperature_c" {
            Colormap::Inferno
        } else if ch_name == "pressure_pa" {
            Colormap::RdBu
        } else {
            self.colormap
        };
        let is_struct_only = matches!(self.mode, PhysicsMode::Structural);

        let (w, h, quad) = match self.slice_axis {
            SliceAxis::Z => {
                let iz = ((self.slice_pos * (f.nz - 1) as f32).round() as usize).clamp(1, f.nz - 2);
                let y_scene = self.slice_pos - 0.5;
                let mut rgba = vec![0u8; f.nx * f.ny * 4];
                for j in 0..f.ny {
                    for i in 0..f.nx {
                        let k = (i * f.ny + j) * f.nz + iz;
                        let off = (j * f.nx + i) * 4;
                        let is_solid = f.solid_mask[k] > 0;
                        if is_struct_only && !is_solid {
                            rgba[off + 3] = 0;
                            continue;
                        }
                        if !is_struct_only && is_solid && ch_name != "temperature_c" && ch_name != "custom_u" {
                            rgba[off] = 15; rgba[off + 1] = 23; rgba[off + 2] = 42; rgba[off + 3] = 30;
                            continue;
                        }
                        let t = ((f.channels[ch_idx][k] - mn) / span).clamp(0.0, 1.0);
                        let rgb = cmap.sample(t);
                        rgba[off] = (rgb[0] * 255.0) as u8;
                        rgba[off + 1] = (rgb[1] * 255.0) as u8;
                        rgba[off + 2] = (rgb[2] * 255.0) as u8;
                        rgba[off + 3] = 220;
                    }
                }
                sh.slice_rgba = rgba;
                let q = [
                    -1.0, y_scene, -0.5, 0.0, 0.0,
                     1.0, y_scene, -0.5, 1.0, 0.0,
                     1.0, y_scene,  0.5, 1.0, 1.0,
                    -1.0, y_scene,  0.5, 0.0, 1.0,
                ];
                (f.nx as u32, f.ny as u32, q)
            }
            SliceAxis::Y => {
                let iy = ((self.slice_pos * (f.ny - 1) as f32).round() as usize).clamp(1, f.ny - 2);
                let z_scene = self.slice_pos - 0.5;
                let mut rgba = vec![0u8; f.nx * f.nz * 4];
                for k_z in 0..f.nz {
                    for i in 0..f.nx {
                        let k = (i * f.ny + iy) * f.nz + k_z;
                        let off = (k_z * f.nx + i) * 4;
                        let is_solid = f.solid_mask[k] > 0;
                        if is_struct_only && !is_solid {
                            rgba[off + 3] = 0;
                            continue;
                        }
                        let t = ((f.channels[ch_idx][k] - mn) / span).clamp(0.0, 1.0);
                        let rgb = cmap.sample(t);
                        rgba[off] = (rgb[0] * 255.0) as u8;
                        rgba[off + 1] = (rgb[1] * 255.0) as u8;
                        rgba[off + 2] = (rgb[2] * 255.0) as u8;
                        rgba[off + 3] = 220;
                    }
                }
                sh.slice_rgba = rgba;
                let q = [
                    -1.0, -0.5, z_scene, 0.0, 0.0,
                     1.0, -0.5, z_scene, 1.0, 0.0,
                     1.0,  0.5, z_scene, 1.0, 1.0,
                    -1.0,  0.5, z_scene, 0.0, 1.0,
                ];
                (f.nx as u32, f.nz as u32, q)
            }
            SliceAxis::X => {
                let ix = ((self.slice_pos * (f.nx - 1) as f32).round() as usize).clamp(1, f.nx - 2);
                let x_scene = self.slice_pos * 2.0 - 1.0;
                let mut rgba = vec![0u8; f.ny * f.nz * 4];
                for k_z in 0..f.nz {
                    for j in 0..f.ny {
                        let k = (ix * f.ny + j) * f.nz + k_z;
                        let off = (k_z * f.ny + j) * 4;
                        let is_solid = f.solid_mask[k] > 0;
                        if is_struct_only && !is_solid {
                            rgba[off + 3] = 0;
                            continue;
                        }
                        let t = ((f.channels[ch_idx][k] - mn) / span).clamp(0.0, 1.0);
                        let rgb = cmap.sample(t);
                        rgba[off] = (rgb[0] * 255.0) as u8;
                        rgba[off + 1] = (rgb[1] * 255.0) as u8;
                        rgba[off + 2] = (rgb[2] * 255.0) as u8;
                        rgba[off + 3] = 220;
                    }
                }
                sh.slice_rgba = rgba;
                let q = [
                    x_scene, -0.5, -0.5, 0.0, 0.0,
                    x_scene, -0.5,  0.5, 1.0, 0.0,
                    x_scene,  0.5,  0.5, 1.0, 1.0,
                    x_scene,  0.5, -0.5, 0.0, 1.0,
                ];
                (f.ny as u32, f.nz as u32, q)
            }
        };
        sh.slice_w = w;
        sh.slice_h = h;
        sh.slice_quad = quad;
        sh.slice_dirty = true;
    }

    pub fn push_field_to_gpu(&self) {
        self.rebuild_mesh_gpu();
        self.rebuild_slice_gpu();

        let Some(f) = self.current_field.as_ref() else {
            return;
        };
        let has_vel = matches!(
            self.mode,
            PhysicsMode::Wind | PhysicsMode::Water | PhysicsMode::Thermal | PhysicsMode::FsiCoupled
        );
        let mut sh = self.vp_shared.lock().unwrap();
        sh.particles_enabled = self.particles_enabled && has_vel;
        sh.particle_count = self.particle_count;
        sh.particle_speed = self.particle_speed;
        sh.streak_len = self.streak_len;

        if has_vel {
            let ux_i = f.channel_index("ux").unwrap_or(0);
            let uy_i = f.channel_index("uy").unwrap_or(1);
            let uz_i = f.channel_index("uz").unwrap_or(2);
            let sdf_i = f.channel_index("sdf");
            let n = f.nx * f.ny * f.nz;
            let mut packed = Vec::with_capacity(n);
            let mut vmax = 0.5f32;
            for k in 0..n {
                let ux = f.channels[ux_i][k];
                let uy = f.channels[uy_i][k];
                let uz = f.channels[uz_i][k];
                let sdf = sdf_i.map(|si| f.channels[si][k]).unwrap_or_else(|| if f.solid_mask[k] > 0 { -0.1 } else { 0.1 });
                let spd = (ux * ux + uy * uy + uz * uz).sqrt();
                if spd > vmax { vmax = spd; }
                packed.push([ux, uy, uz, sdf]);
            }
            sh.vel_sdf_grid = packed;
            sh.grid_dims = [f.nx as u32, f.ny as u32, f.nz as u32];
            sh.grid_domain = [f.lx, f.ly, f.lz];
            sh.vmax = vmax;
            sh.grid_dirty = true;
        }
    }
}
