//! PhysForge CAE — Commercial Native Rust Desktop Multiphysics Engineering Workbench
//! Enterprise SolidWorks-style UX (Ribbon CommandManager + FeatureManager Tree + PropertyManager + 80% wgpu Viewport).

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod mesh_loader;
mod protocol;
mod state;
mod ui;
mod viewport_3d;

use eframe::egui;
use std::time::Instant;

use crate::mesh_loader::load_glb_bytes;
use crate::protocol::{EngineCommand, EngineEvent};
use crate::state::PhysForgeState;
use crate::ui::show_workspace;
use crate::viewport_3d::ViewportGpuResources;

struct PhysForgeApp {
    state: PhysForgeState,
    start_time: Instant,
    last_frame: Instant,
    fps_smooth: f32,
}

impl PhysForgeApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        // Authentic SolidWorks / ANSYS Light Enterprise theme
        let mut visuals = egui::Visuals::light();
        visuals.panel_fill = egui::Color32::from_rgb(243, 246, 250);
        visuals.window_fill = egui::Color32::WHITE;
        visuals.faint_bg_color = egui::Color32::from_rgb(248, 250, 252);
        visuals.extreme_bg_color = egui::Color32::WHITE;
        visuals.selection.bg_fill = egui::Color32::from_rgb(29, 78, 216);
        visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(232, 238, 246);
        visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(219, 234, 254);
        visuals.widgets.active.bg_fill = egui::Color32::from_rgb(191, 219, 254);
        cc.egui_ctx.set_visuals(visuals);

        let mut style = (*cc.egui_ctx.style()).clone();
        style.spacing.item_spacing = egui::vec2(7.0, 5.0);
        style.spacing.button_padding = egui::vec2(9.0, 4.0);
        cc.egui_ctx.set_style(style);

        // Register persistent wgpu GPU resources (pipelines + 200k particle compute shader)
        if let Some(wgpu_state) = cc.wgpu_render_state.as_ref() {
            let gpu_res = ViewportGpuResources::new(
                &wgpu_state.device,
                &wgpu_state.queue,
                wgpu_state.target_format,
            );
            wgpu_state.renderer.write().callback_resources.insert(gpu_res);
        }

        let engine_url = std::env::var("PHYSFORGE_ENGINE_URL")
            .unwrap_or_else(|_| "http://127.0.0.1:8766".to_string());

        Self {
            state: PhysForgeState::new(engine_url),
            start_time: Instant::now(),
            last_frame: Instant::now(),
            fps_smooth: 60.0,
        }
    }

    fn process_engine_events(&mut self) {
        while let Some(ev) = self.state.bridge.try_recv() {
            match ev {
                EngineEvent::Health(Ok(h)) => {
                    self.state.connected = true;
                    self.state.gpu_name = h.gpu.clone();
                    self.state.eq_presets = h.equation_presets.clone();
                    self.state.custom_solvers = h.custom_solvers.clone();
                    if self.state.selected_custom_id.is_empty() {
                        if let Some(first) = self.state.custom_solvers.first() {
                            self.state.selected_custom_id = first.solver_id.clone();
                        }
                    }
                    self.state.status_banner = format!(
                        "Prêt • {} • {} modèles NVIDIA SimReady indexés",
                        h.gpu, h.simready_total
                    );
                    self.state.health = Some(h);
                    self.state.request_solve();
                }
                EngineEvent::Health(Err(e)) => {
                    self.state.connected = false;
                    self.state.status_banner = format!("Moteur de calcul hors ligne ({e})");
                }
                EngineEvent::CuratedAssets(Ok(items)) => {
                    self.state.curated_assets = items;
                }
                EngineEvent::CuratedAssets(Err(_)) => {}
                EngineEvent::SimReadyResults(Ok(items)) => {
                    self.state.simready_results = items;
                }
                EngineEvent::SimReadyResults(Err(e)) => {
                    self.state.status_banner = format!("Erreur recherche SimReady: {e}");
                }
                EngineEvent::GlbDownloaded { asset_id, bytes } => match bytes {
                    Ok(raw) => match load_glb_bytes(&asset_id, &raw) {
                        Ok(mesh) => {
                            let tris = mesh.triangle_count();
                            let pts = mesh.sample_surface_points_physical(7500);
                            self.state.mesh_cache.insert(asset_id.clone(), mesh.clone());
                            self.state.active_mesh = mesh;
                            self.state.shape_id = format!("mesh:{asset_id}");
                            self.state.rebuild_mesh_gpu();
                            self.state.status_banner = format!("Modèle {asset_id} chargé ({tris} tris) — calcul SDF 3D GPU...");
                            self.state.bridge.send(EngineCommand::RegisterMesh {
                                asset_id,
                                points_xyz: pts,
                            });
                        }
                        Err(e) => {
                            self.state.status_banner = format!("Erreur décodage GLB {asset_id}: {e}");
                        }
                    },
                    Err(e) => {
                        self.state.status_banner = format!("Erreur téléchargement {asset_id}: {e}");
                    }
                },
                EngineEvent::MeshRegistered { asset_id, result } => match result {
                    Ok(info) => {
                        let ms = info.get("build_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
                        self.state.status_banner = format!("Géométrie {asset_id} prête (SDF 3D GPU en {ms:.0} ms)");
                        self.state.request_solve();
                    }
                    Err(e) => {
                        self.state.status_banner = format!("Erreur SDF {asset_id}: {e}");
                    }
                },
                EngineEvent::Solved { frames, is_sweep } => {
                    self.state.in_flight = false;
                    match frames {
                        Ok(mut list) if !list.is_empty() => {
                            if is_sweep {
                                let b = list.len();
                                let tms = list[0].total_ms;
                                let fps = list[0].throughput_fps;
                                self.state.status_banner = format!(
                                    "Batch GPU ×{b} terminé : {tms:.1} ms ({fps:.0} FPS IA)"
                                );
                                self.state.sweep_frames = list;
                                self.state.sweep_idx = 0;
                                self.state.sweep_playing = true;
                                self.apply_sweep_frame(0);
                            } else if self.state.auto_batch_anim && list.len() > 1 {
                                for f in list {
                                    self.state.anim_queue.push_back(f);
                                }
                            } else {
                                self.state.current_field = Some(list.remove(0));
                                self.state.push_field_to_gpu();
                            }
                        }
                        Ok(_) => {}
                        Err(e) => {
                            self.state.status_banner = format!("Erreur solveur: {e}");
                        }
                    }
                    if self.state.dirty_solve && !self.state.in_flight {
                        self.state.dirty_solve = false;
                        self.state.request_solve();
                    }
                }
                EngineEvent::DuelDone(res) => {
                    self.state.duel_running = false;
                    match res {
                        Ok(d) => {
                            self.state.status_banner = format!(
                                "Duel {} : IA {:.2} ms vs Réf {:.1} ms → ×{:.0} plus rapide",
                                d.solver_name, d.ai_ms, d.ref_ms, d.speedup
                            );
                            self.state.duel_history.push(d);
                        }
                        Err(e) => {
                            self.state.status_banner = format!("Erreur duel: {e}");
                        }
                    }
                }
                EngineEvent::EquationValidated(res) => match res {
                    Ok(v) => {
                        if v.get("ok").and_then(|x| x.as_bool()).unwrap_or(false) {
                            let canon = v.get("canonical_residual").and_then(|x| x.as_str()).unwrap_or("OK");
                            self.state.eq_editor.validation_ok = true;
                            self.state.eq_editor.validation_msg = format!("✓ EDP compilée : {canon}");
                        } else {
                            let err = v.get("error").and_then(|x| x.as_str()).unwrap_or("Erreur");
                            self.state.eq_editor.validation_ok = false;
                            self.state.eq_editor.validation_msg = format!("✗ {err}");
                        }
                    }
                    Err(e) => {
                        self.state.eq_editor.validation_ok = false;
                        self.state.eq_editor.validation_msg = format!("✗ {e}");
                    }
                },
                EngineEvent::TrainerStatus(res) => match res {
                    Ok(st) => {
                        let just_finished = self.state.trainer.state == "running" && st.state == "done";
                        self.state.trainer = st;
                        if just_finished {
                            self.state.status_banner = self.state.trainer.stage.clone();
                            self.state.bridge.send(EngineCommand::Health);
                        }
                    }
                    Err(e) => {
                        self.state.status_banner = format!("Erreur trainer: {e}");
                    }
                },
            }
        }
    }

    fn apply_sweep_frame(&mut self, idx: usize) {
        if let Some(f) = self.state.sweep_frames.get(idx).cloned() {
            if let Some(pose) = f.meta.get("pose") {
                if let Some(v) = pose.get("cx").and_then(|x| x.as_f64()) { self.state.cx = v as f32; }
                if let Some(v) = pose.get("cy").and_then(|x| x.as_f64()) { self.state.cy = v as f32; }
                if let Some(v) = pose.get("cz").and_then(|x| x.as_f64()) { self.state.cz = v as f32; }
                if let Some(v) = pose.get("yaw").and_then(|x| x.as_f64()) { self.state.yaw_deg = (v as f32).to_degrees(); }
                if let Some(v) = pose.get("pitch").and_then(|x| x.as_f64()) { self.state.pitch_deg = (v as f32).to_degrees(); }
            }
            self.state.current_field = Some(f);
            self.state.push_field_to_gpu();
        }
    }
}

impl eframe::App for PhysForgeApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32().clamp(0.001, 0.05);
        self.last_frame = now;
        let time_sec = now.duration_since(self.start_time).as_secs_f32();
        self.fps_smooth = self.fps_smooth * 0.92 + (1.0 / dt) * 0.08;

        self.process_engine_events();

        let now_s = time_sec as f64;
        if self.state.trainer.state == "running" && now_s - self.state.last_trainer_poll > 0.4 {
            self.state.last_trainer_poll = now_s;
            self.state.bridge.send(EngineCommand::PollTrainer);
        }

        if self.state.auto_batch_anim {
            if self.state.anim_queue.len() <= (self.state.batch_size / 3).max(2) {
                self.state.request_auto_anim_batch();
            }
            self.state.sweep_accum += dt;
            if self.state.sweep_accum >= 0.042 {
                self.state.sweep_accum = 0.0;
                if let Some(f) = self.state.anim_queue.pop_front() {
                    if let Some(pose) = f.meta.get("pose") {
                        if let Some(v) = pose.get("cx").and_then(|x| x.as_f64()) { self.state.cx = v as f32; }
                        if let Some(v) = pose.get("cy").and_then(|x| x.as_f64()) { self.state.cy = v as f32; }
                        if let Some(v) = pose.get("cz").and_then(|x| x.as_f64()) { self.state.cz = v as f32; }
                        if let Some(v) = pose.get("yaw").and_then(|x| x.as_f64()) { self.state.yaw_deg = (v as f32).to_degrees(); }
                    }
                    self.state.current_field = Some(f);
                    self.state.push_field_to_gpu();
                }
            }
        } else if self.state.sweep_playing && !self.state.sweep_frames.is_empty() {
            self.state.sweep_accum += dt;
            if self.state.sweep_accum >= 0.075 {
                self.state.sweep_accum = 0.0;
                self.state.sweep_idx = (self.state.sweep_idx + 1) % self.state.sweep_frames.len();
                self.apply_sweep_frame(self.state.sweep_idx);
            }
        }

        show_workspace(ctx, &mut self.state, dt, time_sec, self.fps_smooth);
        ctx.request_repaint();
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("PhysForge CAE — Multiphysics & AI Engineering Workbench")
            .with_inner_size([1560.0, 920.0])
            .with_min_inner_size([1024.0, 680.0]),
        renderer: eframe::Renderer::Wgpu,
        depth_buffer: 32,
        ..Default::default()
    };

    eframe::run_native(
        "PhysForge CAE",
        options,
        Box::new(|cc| Ok(Box::new(PhysForgeApp::new(cc)))),
    )
}
