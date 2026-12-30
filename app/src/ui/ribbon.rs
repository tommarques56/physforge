//! SolidWorks-inspired Top CommandManager Ribbon (Clean, uncluttered, task-focused).

use eframe::egui;

use crate::mesh_loader::load_local_cad_file;
use crate::protocol::EngineCommand;
use crate::state::{PhysicsMode, PhysForgeState, RibbonTab, TreeNode};

const ACCENT_BLUE: egui::Color32 = egui::Color32::from_rgb(29, 78, 216);
const TAB_BG: egui::Color32 = egui::Color32::WHITE;
const RIBBON_BG: egui::Color32 = egui::Color32::from_rgb(241, 245, 249);
const BORDER: egui::Color32 = egui::Color32::from_rgb(203, 213, 225);

pub fn show(ctx: &egui::Context, s: &mut PhysForgeState) {
    // Row 1: Application bar + Ribbon Tab Strip
    egui::TopBottomPanel::top("ribbon_tabs")
        .exact_height(32.0)
        .frame(
            egui::Frame::NONE
                .fill(TAB_BG)
                .inner_margin(egui::Margin::symmetric(12, 4))
                .stroke(egui::Stroke::new(1.0_f32, BORDER)),
        )
        .show(ctx, |ui| {
            ui.horizontal_centered(|ui| {
                ui.label(
                    egui::RichText::new("PHYSFORGE CAE")
                        .strong()
                        .size(13.0)
                        .color(egui::Color32::from_rgb(15, 23, 42)),
                );
                ui.add_space(14.0);

                for (tab, label) in [
                    (RibbonTab::Model, "Modèle"),
                    (RibbonTab::Simulation, "Simulation"),
                    (RibbonTab::Results, "Résultats"),
                    (RibbonTab::EquationStudio, "Studio EDP"),
                    (RibbonTab::Benchmark, "Benchmark"),
                ] {
                    let active = s.ribbon_tab == tab;
                    let text = egui::RichText::new(label).size(12.5).color(if active {
                        egui::Color32::WHITE
                    } else {
                        egui::Color32::from_rgb(51, 65, 85)
                    });
                    let btn = egui::Button::new(text)
                        .fill(if active { ACCENT_BLUE } else { egui::Color32::TRANSPARENT })
                        .corner_radius(4.0)
                        .min_size(egui::vec2(78.0, 22.0));
                    if ui.add(btn).clicked() {
                        s.ribbon_tab = tab;
                    }
                    ui.add_space(2.0);
                }

                // Right side: discrete GPU health & Server connection toggle
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("Serveur").clicked() {
                        s.show_server_popup = !s.show_server_popup;
                    }
                    ui.add_space(8.0);
                    let dot = if s.connected {
                        egui::Color32::from_rgb(22, 163, 74)
                    } else {
                        egui::Color32::from_rgb(220, 38, 38)
                    };
                    ui.label(
                        egui::RichText::new(&s.gpu_name)
                            .size(11.5)
                            .color(egui::Color32::from_rgb(51, 65, 85)),
                    );
                    ui.colored_label(dot, "●");
                });
            });
        });

    // Optional clean Server Connection Popover (hidden by default to keep top bar clean!)
    if s.show_server_popup {
        egui::Window::new("Connexion Compute Engine")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-12.0, 38.0))
            .show(ctx, |ui| {
                ui.label("Adresse du moteur GPU (local ou cloud) :");
                ui.add(egui::TextEdit::singleline(&mut s.engine_url).desired_width(240.0));
                ui.horizontal(|ui| {
                    if ui.button("Reconnecter").clicked() {
                        s.bridge = crate::protocol::EngineBridge::spawn(s.engine_url.clone());
                        s.bridge.send(EngineCommand::Health);
                        s.bridge.send(EngineCommand::CuratedAssets);
                        s.show_server_popup = false;
                    }
                    if ui.button("Fermer").clicked() {
                        s.show_server_popup = false;
                    }
                });
            });
    }

    // Row 2: Contextual CommandManager Tool Bar (only 5-6 clean actions for active tab!)
    egui::TopBottomPanel::top("ribbon_commands")
        .exact_height(42.0)
        .frame(
            egui::Frame::NONE
                .fill(RIBBON_BG)
                .inner_margin(egui::Margin::symmetric(12, 6))
                .stroke(egui::Stroke::new(1.0_f32, BORDER)),
        )
        .show(ctx, |ui| {
            ui.horizontal_centered(|ui| match s.ribbon_tab {
                RibbonTab::Model => {
                    if primary_btn(ui, "Importer CAD (.glb/.stl/.obj)").clicked() {
                        open_local_cad_dialog(s);
                    }
                    ui.separator();
                    if tool_btn(ui, "Bibliothèque NVIDIA SimReady", s.selected_node == TreeNode::Geometry).clicked() {
                        s.selected_node = TreeNode::Geometry;
                    }
                    if tool_btn(ui, "Position & Échelle", s.selected_node == TreeNode::Transform).clicked() {
                        s.selected_node = TreeNode::Transform;
                    }
                    ui.separator();
                    if tool_btn(ui, "Filaire CAD", s.show_wireframe).clicked() {
                        s.show_wireframe = !s.show_wireframe;
                        s.rebuild_mesh_gpu();
                    }
                    if ui.button("Centrer Vue").clicked() {
                        s.camera = Default::default();
                    }
                }
                RibbonTab::Simulation => {
                    ui.label(egui::RichText::new("Physique :").size(12.0).color(egui::Color32::from_rgb(71, 85, 105)));
                    for (m, lbl) in [
                        (PhysicsMode::FsiCoupled, "FSI 3-en-1"),
                        (PhysicsMode::Wind, "Vent"),
                        (PhysicsMode::Water, "Eau"),
                        (PhysicsMode::Structural, "Structure"),
                        (PhysicsMode::Thermal, "Thermique"),
                        (PhysicsMode::Custom, "Custom EDP"),
                    ] {
                        if tool_btn(ui, lbl, s.mode == m).clicked() {
                            s.mode = m;
                            s.sweep_playing = false;
                            match m {
                                PhysicsMode::Wind | PhysicsMode::Water => s.selected_node = TreeNode::Fluid,
                                PhysicsMode::Structural => s.selected_node = TreeNode::Structural,
                                PhysicsMode::Thermal => s.selected_node = TreeNode::Thermal,
                                _ => {}
                            }
                            s.request_solve();
                        }
                    }
                    ui.separator();
                    if primary_btn(ui, "▶ Calculer").clicked() {
                        s.request_solve();
                    }
                    if tool_btn(ui, "Sweep 360° GPU", s.sweep_playing).clicked() {
                        s.run_gpu_sweep_360();
                    }
                    let anim_txt = if s.auto_batch_anim { "⏸ Stop Batch" } else { "Anim Batch" };
                    if tool_btn(ui, anim_txt, s.auto_batch_anim).clicked() {
                        s.auto_batch_anim = !s.auto_batch_anim;
                        s.sweep_playing = false;
                        if s.auto_batch_anim {
                            s.request_auto_anim_batch();
                        } else {
                            s.anim_queue.clear();
                        }
                    }
                }
                RibbonTab::Results => {
                    ui.label(egui::RichText::new("Surface 3D :").size(12.0).color(egui::Color32::from_rgb(71, 85, 105)));
                    for (idx, lbl) in [(0usize, "Matériau"), (1, "Champ Principal"), (2, "Champ Secondaire")] {
                        if tool_btn(ui, lbl, s.surface_field_idx == idx).clicked() {
                            s.surface_field_idx = idx;
                            s.rebuild_mesh_gpu();
                        }
                    }
                    ui.separator();
                    if tool_btn(ui, "Plan de Coupe", s.slice_visible).clicked() {
                        s.slice_visible = !s.slice_visible;
                        s.selected_node = TreeNode::Display;
                        s.rebuild_slice_gpu();
                    }
                    if tool_btn(ui, "Particules GPU", s.particles_enabled).clicked() {
                        s.particles_enabled = !s.particles_enabled;
                        s.selected_node = TreeNode::Display;
                        s.push_field_to_gpu();
                    }
                    if tool_btn(ui, "Déformation Flexion", s.enable_deform).clicked() {
                        s.enable_deform = !s.enable_deform;
                        s.rebuild_mesh_gpu();
                    }
                    if tool_btn(ui, "Filaire", s.show_wireframe).clicked() {
                        s.show_wireframe = !s.show_wireframe;
                        s.rebuild_mesh_gpu();
                    }
                }
                RibbonTab::EquationStudio => {
                    ui.label(egui::RichText::new("Atelier de Création de Solveurs IA (SymPy → 3D PI-TFNO)").strong());
                    ui.separator();
                    if ui.button("← Retour au Viewport 3D").clicked() {
                        s.ribbon_tab = RibbonTab::Simulation;
                    }
                }
                RibbonTab::Benchmark => {
                    ui.label(egui::RichText::new("Comparaison Certifiée : IA 3D PI-TFNO vs Solveurs Numériques (CFD / FEM / FVM)").strong());
                    ui.separator();
                    if ui.button("← Retour au Viewport 3D").clicked() {
                        s.ribbon_tab = RibbonTab::Simulation;
                    }
                }
            });
        });
}

fn primary_btn(ui: &mut egui::Ui, label: &str) -> egui::Response {
    ui.add(
        egui::Button::new(egui::RichText::new(label).size(12.0).strong().color(egui::Color32::WHITE))
            .fill(ACCENT_BLUE)
            .corner_radius(4.0)
            .min_size(egui::vec2(0.0, 26.0)),
    )
}

fn tool_btn(ui: &mut egui::Ui, label: &str, active: bool) -> egui::Response {
    let fill = if active {
        egui::Color32::from_rgb(219, 234, 254)
    } else {
        egui::Color32::WHITE
    };
    let stroke = if active {
        egui::Stroke::new(1.0_f32, ACCENT_BLUE)
    } else {
        egui::Stroke::new(1.0_f32, BORDER)
    };
    ui.add(
        egui::Button::new(egui::RichText::new(label).size(12.0).color(if active {
            ACCENT_BLUE
        } else {
            egui::Color32::from_rgb(30, 41, 59)
        }))
        .fill(fill)
        .stroke(stroke)
        .corner_radius(4.0)
        .min_size(egui::vec2(0.0, 26.0)),
    )
}

pub fn open_local_cad_dialog(s: &mut PhysForgeState) {
    if let Some(path) = rfd::FileDialog::new()
        .add_filter("Modèles 3D CAD", &["glb", "stl", "obj"])
        .pick_file()
    {
        match load_local_cad_file(&path) {
            Ok(mesh) => {
                let asset_id = format!(
                    "local_{}",
                    mesh.name
                        .chars()
                        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                        .collect::<String>()
                );
                let pts = mesh.sample_surface_points_physical(7500);
                s.mesh_cache.insert(asset_id.clone(), mesh.clone());
                s.active_mesh = mesh;
                s.shape_id = format!("mesh:{asset_id}");
                s.rebuild_mesh_gpu();
                s.status_banner = format!("Calcul SDF 3D GPU pour {}...", asset_id);
                s.bridge.send(EngineCommand::RegisterMesh {
                    asset_id,
                    points_xyz: pts,
                });
            }
            Err(e) => {
                s.status_banner = format!("Erreur chargement CAD: {e}");
            }
        }
    }
}
