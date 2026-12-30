//! SolidWorks-inspired Single Left Sidebar:
//!   Top: FeatureManager Design Tree (clean hierarchical study outline)
//!   Bottom: Contextual PropertyManager (ONLY shows properties for the selected tree item!)

use eframe::egui;

use crate::mesh_loader::Colormap;
use crate::protocol::EngineCommand;
use crate::state::{PhysicsMode, PhysForgeState, SliceAxis, TreeNode};
use crate::ui::ribbon::open_local_cad_dialog;

const PANEL_BG: egui::Color32 = egui::Color32::from_rgb(244, 246, 250);
const CARD_BG: egui::Color32 = egui::Color32::WHITE;
const BORDER: egui::Color32 = egui::Color32::from_rgb(203, 213, 225);

pub fn show(ctx: &egui::Context, s: &mut PhysForgeState) {
    egui::SidePanel::left("feature_manager")
        .resizable(true)
        .default_width(282.0)
        .min_width(240.0)
        .max_width(380.0)
        .frame(
            egui::Frame::NONE
                .fill(PANEL_BG)
                .inner_margin(egui::Margin::same(10))
                .stroke(egui::Stroke::new(1.0_f32, BORDER)),
        )
        .show(ctx, |ui| {
            // ==================== TOP: FEATUREMANAGER DESIGN TREE ====================
            ui.label(
                egui::RichText::new("ARBRE DE CONCEPTION")
                    .size(10.5)
                    .strong()
                    .color(egui::Color32::from_rgb(71, 85, 105)),
            );
            ui.add_space(4.0);

            egui::Frame::NONE
                .fill(CARD_BG)
                .corner_radius(5.0)
                .stroke(egui::Stroke::new(1.0_f32, BORDER))
                .inner_margin(egui::Margin::same(6))
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new("▼  Étude Multiphysique 1")
                            .strong()
                            .size(12.0)
                            .color(egui::Color32::from_rgb(15, 23, 42)),
                    );
                    ui.add_space(3.0);

                    let nodes: [(TreeNode, &str, String); 7] = [
                        (TreeNode::Geometry, "Géométrie 3D", short_name(&s.active_mesh.name, 16)),
                        (TreeNode::Transform, "Position & Orientation", format!("{:.0}° / {:.2}×", s.yaw_deg, s.scale)),
                        (TreeNode::Fluid, "Fluide (Vent / Eau)", format!("{:.0} m/s • Re {:.0}", s.v_in, s.re)),
                        (TreeNode::Structural, "Matériau & Efforts", format!("{} • {:.0} N", s.material, s.force_z_n.abs())),
                        (TreeNode::Thermal, "Thermique", format!("Q={:.1} • {:.0}°C", s.heat_power, s.t_ambient_c)),
                        (TreeNode::Display, "Affichage & Particules", format!("{}k part.", s.particle_count / 1000)),
                        (TreeNode::BatchGpu, "Batch GPU & Grille", format!("B={} • {}", s.batch_size, if s.superres { "HD" } else { "Std" })),
                    ];

                    for (node, label, detail) in nodes {
                        let selected = s.selected_node == node;
                        let resp = ui.horizontal(|ui| {
                            ui.add_space(10.0);
                            let r = ui.selectable_label(selected, egui::RichText::new(label).size(12.0));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.label(
                                    egui::RichText::new(detail)
                                        .size(10.5)
                                        .color(egui::Color32::from_rgb(100, 116, 139)),
                                );
                            });
                            r
                        });
                        if resp.inner.clicked() {
                            s.selected_node = node;
                        }
                    }
                });

            ui.add_space(10.0);
            ui.separator();
            ui.add_space(6.0);

            // ==================== BOTTOM: CONTEXTUAL PROPERTYMANAGER ====================
            let header_title = match s.selected_node {
                TreeNode::Geometry => "PROPRIÉTÉS — GÉOMÉTRIE 3D",
                TreeNode::Transform => "PROPRIÉTÉS — POSITION & ÉCHELLE",
                TreeNode::Fluid => "PROPRIÉTÉS — FLUIDE (VENT / EAU)",
                TreeNode::Structural => "PROPRIÉTÉS — MATÉRIAU & EFFORTS",
                TreeNode::Thermal => "PROPRIÉTÉS — THERMIQUE 3D",
                TreeNode::Display => "PROPRIÉTÉS — AFFICHAGE & PARTICULES",
                TreeNode::BatchGpu => "PROPRIÉTÉS — BATCH GPU & QUALITÉ",
            };
            ui.label(
                egui::RichText::new(header_title)
                    .size(10.5)
                    .strong()
                    .color(egui::Color32::from_rgb(29, 78, 216)),
            );
            ui.add_space(6.0);

            egui::ScrollArea::vertical().show(ui, |ui| match s.selected_node {
                TreeNode::Geometry => prop_geometry(ui, s),
                TreeNode::Transform => prop_transform(ui, s),
                TreeNode::Fluid => prop_fluid(ui, s),
                TreeNode::Structural => prop_structural(ui, s),
                TreeNode::Thermal => prop_thermal(ui, s),
                TreeNode::Display => prop_display(ui, s),
                TreeNode::BatchGpu => prop_batch_gpu(ui, s),
            });
        });
}

fn prop_geometry(ui: &mut egui::Ui, s: &mut PhysForgeState) {
    if ui
        .add_sized([ui.available_width(), 28.0], egui::Button::new("Importer fichier CAD (.glb / .stl / .obj)"))
        .clicked()
    {
        open_local_cad_dialog(s);
    }

    ui.add_space(8.0);
    ui.label(egui::RichText::new("Modèles 3D NVIDIA SimReady (HF)").strong().size(11.5));
    ui.add_space(4.0);
    let curated = s.curated_assets.clone();
    egui::Grid::new("sw_curated").num_columns(2).spacing([6.0, 4.0]).show(ui, |ui| {
        for (i, item) in curated.iter().enumerate() {
            let sel = s.shape_id == format!("mesh:{}", item.asset);
            if ui
                .selectable_label(sel, &item.label)
                .on_hover_text(format!("{} • {} tris • {:.1} MB", item.asset, item.triangles, item.size_mb))
                .clicked()
            {
                s.select_simready_asset(&item.asset);
            }
            if i % 2 == 1 {
                ui.end_row();
            }
        }
    });

    ui.add_space(8.0);
    ui.horizontal(|ui| {
        let r = ui.add(
            egui::TextEdit::singleline(&mut s.simready_query)
                .desired_width(ui.available_width() - 68.0)
                .hint_text("Chercher 2 595 GLB..."),
        );
        let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        if ui.button("Chercher").clicked() || enter {
            s.bridge.send(EngineCommand::SearchSimReady(s.simready_query.clone()));
        }
    });

    if !s.simready_results.is_empty() {
        ui.add_space(4.0);
        let items = s.simready_results.clone();
        egui::Frame::NONE
            .fill(CARD_BG)
            .corner_radius(4.0)
            .inner_margin(4.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().max_height(130.0).show(ui, |ui| {
                    for it in &items {
                        if ui
                            .selectable_label(
                                s.shape_id == format!("mesh:{}", it.asset),
                                format!("{} ({:.1} MB)", it.asset, it.size_mb),
                            )
                            .clicked()
                        {
                            s.select_simready_asset(&it.asset);
                        }
                    }
                });
            });
    }

    ui.add_space(10.0);
    ui.label(egui::RichText::new("Primitives Ingénierie").strong().size(11.5));
    ui.add_space(4.0);
    egui::Grid::new("sw_prims").num_columns(2).spacing([6.0, 4.0]).show(ui, |ui| {
        for (i, (id, lbl)) in [
            ("beam", "Poutre"),
            ("bracket", "Équerre"),
            ("plate", "Plaque"),
            ("heatsink", "Dissipateur"),
            ("hydrofoil", "Hydrofoil"),
            ("cylinder", "Cylindre"),
            ("sphere", "Sphère"),
        ]
        .iter()
        .enumerate()
        {
            if ui.selectable_label(s.shape_id == *id, *lbl).clicked() {
                s.select_procedural_shape(id);
            }
            if i % 2 == 1 {
                ui.end_row();
            }
        }
    });
}

fn prop_transform(ui: &mut egui::Ui, s: &mut PhysForgeState) {
    let mut ch = false;
    ch |= ui.add(egui::Slider::new(&mut s.cx, 0.35..=1.55).text("X (Flux)")).changed();
    ch |= ui.add(egui::Slider::new(&mut s.cy, 0.20..=0.80).text("Y (Largeur)")).changed();
    ch |= ui.add(egui::Slider::new(&mut s.cz, 0.20..=0.80).text("Z (Hauteur)")).changed();
    ui.add_space(4.0);
    ch |= ui.add(egui::Slider::new(&mut s.scale, 0.55..=1.55).text("Échelle")).changed();
    ch |= ui.add(egui::Slider::new(&mut s.yaw_deg, -180.0..=180.0).text("Lacet (°)")).changed();
    ch |= ui.add(egui::Slider::new(&mut s.pitch_deg, -90.0..=90.0).text("Tangage (°)")).changed();
    ui.add_space(8.0);
    if ui.button("Réinitialiser Position").clicked() {
        s.cx = 0.85; s.cy = 0.50; s.cz = 0.50; s.scale = 1.0; s.yaw_deg = 0.0; s.pitch_deg = 0.0;
        ch = true;
    }
    if ch {
        s.sweep_playing = false;
        s.rebuild_mesh_gpu();
        s.request_solve();
    }
}

fn prop_fluid(ui: &mut egui::Ui, s: &mut PhysForgeState) {
    let mut ch = false;
    ui.horizontal(|ui| {
        ui.label("Milieu :");
        if ui.selectable_label(s.mode == PhysicsMode::Wind, "Air (Vent)").clicked() {
            s.mode = PhysicsMode::Wind;
            s.v_in = 30.0;
            ch = true;
        }
        if ui.selectable_label(s.mode == PhysicsMode::Water, "Eau").clicked() {
            s.mode = PhysicsMode::Water;
            s.v_in = 3.0;
            ch = true;
        }
        if ui.selectable_label(s.mode == PhysicsMode::FsiCoupled, "FSI").clicked() {
            s.mode = PhysicsMode::FsiCoupled;
            ch = true;
        }
    });
    ui.add_space(6.0);
    let max_v = if s.mode == PhysicsMode::Water { 25.0 } else { 120.0 };
    ch |= ui.add(egui::Slider::new(&mut s.v_in, 0.5..=max_v).text("Vitesse (m/s)")).changed();
    ch |= ui.add(egui::Slider::new(&mut s.re, 50.0..=280.0).text("Reynolds")).changed();

    if s.mode == PhysicsMode::Custom {
        ui.separator();
        prop_custom_params(ui, s, &mut ch);
    }
    if ch {
        s.sweep_playing = false;
        s.request_solve();
    }
}

fn prop_structural(ui: &mut egui::Ui, s: &mut PhysForgeState) {
    let mut ch = false;
    ui.label(egui::RichText::new("Matériau").strong().size(11.5));
    ui.horizontal_wrapped(|ui| {
        for (key, lbl, e, nu, ym) in [
            ("steel", "Acier S355", 210.0, 0.30, 355.0),
            ("aluminum", "Alu 6061", 69.0, 0.33, 276.0),
            ("titanium", "Titane", 114.0, 0.34, 880.0),
            ("carbon_cf", "Carbone", 135.0, 0.28, 600.0),
            ("abs_plastic", "ABS", 2.3, 0.38, 42.0),
        ] {
            if ui.selectable_label(s.material == key, lbl).clicked() {
                s.material = key.into();
                s.e_gpa = e;
                s.nu = nu;
                s.yield_mpa = ym;
                ch = true;
            }
        }
    });
    ui.add_space(4.0);
    ch |= ui.add(egui::Slider::new(&mut s.e_gpa, 1.0..=300.0).text("Young E (GPa)")).changed();
    ch |= ui.add(egui::Slider::new(&mut s.nu, 0.18..=0.42).text("Poisson ν")).changed();

    ui.add_space(6.0);
    ui.label(egui::RichText::new("Appuis & Encastrement").strong().size(11.5));
    ui.horizontal(|ui| {
        for (k, lbl) in [("left_x", "Gauche (-X)"), ("bottom_z", "Base (-Z)"), ("both_x", "2 Bouts")] {
            if ui.selectable_label(s.clamp_mode == k, lbl).clicked() {
                s.clamp_mode = k.into();
                ch = true;
            }
        }
    });

    ui.add_space(6.0);
    ui.label(egui::RichText::new("Efforts Appliqués (N)").strong().size(11.5));
    ch |= ui.add(egui::Slider::new(&mut s.force_x_n, -15000.0..=15000.0).text("Fx (N)")).changed();
    ch |= ui.add(egui::Slider::new(&mut s.force_y_n, -15000.0..=15000.0).text("Fy (N)")).changed();
    ch |= ui.add(egui::Slider::new(&mut s.force_z_n, -20000.0..=20000.0).text("Fz Flexion (N)")).changed();

    ui.add_space(6.0);
    let mut vis = ui.checkbox(&mut s.enable_deform, "Déformation 3D en direct").changed();
    vis |= ui.add(egui::Slider::new(&mut s.deform_amp, 0.0..=3.0).text("Amplification")).changed();
    if vis {
        s.rebuild_mesh_gpu();
    }
    if ch {
        s.sweep_playing = false;
        s.request_solve();
    }
}

fn prop_thermal(ui: &mut egui::Ui, s: &mut PhysForgeState) {
    let mut ch = false;
    ch |= ui.add(egui::Slider::new(&mut s.heat_power, 0.2..=4.5).text("Source Q")).changed();
    ch |= ui.add(egui::Slider::new(&mut s.k_ratio, 0.5..=14.0).text("Ratio k_s/k_f")).changed();
    ch |= ui.add(egui::Slider::new(&mut s.peclet, 3.0..=75.0).text("Peclet")).changed();
    ch |= ui.add(egui::Slider::new(&mut s.t_ambient_c, -10.0..=60.0).text("T ambiante (°C)")).changed();
    if ch {
        s.sweep_playing = false;
        s.request_solve();
    }
}

fn prop_display(ui: &mut egui::Ui, s: &mut PhysForgeState) {
    ui.label(egui::RichText::new("Particules GPU (WGSL Compute)").strong().size(11.5));
    let mut p_ch = ui.checkbox(&mut s.particles_enabled, "Activer lignes de courant").changed();
    let mut pc_f = s.particle_count as f32;
    if ui.add(egui::Slider::new(&mut pc_f, 2000.0..=200_000.0).step_by(1000.0).text("Nombre")).changed() {
        s.particle_count = pc_f as u32;
        p_ch = true;
    }
    ui.horizontal(|ui| {
        for (n, lbl) in [(5_000, "5k"), (25_000, "25k"), (50_000, "50k"), (100_000, "100k"), (200_000, "200k")] {
            if ui.selectable_label(s.particle_count == n, lbl).clicked() {
                s.particle_count = n;
                p_ch = true;
            }
        }
    });
    p_ch |= ui.add(egui::Slider::new(&mut s.particle_speed, 0.2..=2.5).text("Vitesse")).changed();
    p_ch |= ui.add(egui::Slider::new(&mut s.streak_len, 0.3..=2.5).text("Traînée")).changed();
    if p_ch {
        s.push_field_to_gpu();
    }

    ui.add_space(8.0);
    ui.separator();
    ui.label(egui::RichText::new("Plan de Coupe Volumétrique").strong().size(11.5));
    let mut sl_ch = ui.checkbox(&mut s.slice_visible, "Afficher le plan de coupe").changed();
    if s.slice_visible {
        ui.horizontal(|ui| {
            for (ax, lbl) in [(SliceAxis::Z, "XY (Z)"), (SliceAxis::Y, "XZ (Y)"), (SliceAxis::X, "YZ (X)")] {
                if ui.selectable_label(s.slice_axis == ax, lbl).clicked() {
                    s.slice_axis = ax;
                    sl_ch = true;
                }
            }
        });
        sl_ch |= ui.add(egui::Slider::new(&mut s.slice_pos, 0.06..=0.94).text("Position")).changed();
        sl_ch |= ui.add(egui::Slider::new(&mut s.slice_opacity, 0.1..=0.95).text("Opacité")).changed();
        ui.horizontal(|ui| {
            ui.label("Champ :");
            for (idx, lbl) in [(0usize, "1"), (1, "2"), (2, "3")] {
                if ui.selectable_label(s.slice_field_idx == idx, lbl).clicked() {
                    s.slice_field_idx = idx;
                    sl_ch = true;
                }
            }
        });
    }

    ui.add_space(6.0);
    let mut cm_ch = false;
    ui.horizontal(|ui| {
        ui.label("Palette :");
        for (cm, lbl) in [(Colormap::Turbo, "Turbo"), (Colormap::Inferno, "Inferno"), (Colormap::RdBu, "RdBu")] {
            if ui.selectable_label(s.colormap == cm, lbl).clicked() {
                s.colormap = cm;
                cm_ch = true;
            }
        }
    });
    if cm_ch {
        s.rebuild_mesh_gpu();
        s.rebuild_slice_gpu();
    } else if sl_ch {
        s.rebuild_slice_gpu();
    }
}

fn prop_batch_gpu(ui: &mut egui::Ui, s: &mut PhysForgeState) {
    ui.label(egui::RichText::new("Taille de Batch GPU (Parallèle)").strong().size(11.5));
    ui.horizontal(|ui| {
        for bs in [1usize, 4, 8, 16, 32] {
            if ui.selectable_label(s.batch_size == bs, format!("×{bs}")).clicked() {
                s.batch_size = bs;
            }
        }
    });
    ui.add_space(6.0);
    if ui.checkbox(&mut s.superres, "Super-Résolution HD 2× (128×64×64)").changed() {
        s.request_solve();
    }
    ui.add_space(8.0);
    if ui.button("Lancer Sweep 360° en 1 Batch GPU").clicked() {
        s.run_gpu_sweep_360();
    }

    if s.mode == PhysicsMode::Custom {
        ui.separator();
        let mut ch = false;
        prop_custom_params(ui, s, &mut ch);
        if ch {
            s.request_solve();
        }
    }
}

fn prop_custom_params(ui: &mut egui::Ui, s: &mut PhysForgeState, changed: &mut bool) {
    let solvers = s.custom_solvers.clone();
    if solvers.is_empty() {
        ui.small("Créez un solveur dans l'onglet Studio EDP.");
        return;
    }
    egui::ComboBox::from_label("Solveur Custom")
        .selected_text(&s.selected_custom_id)
        .show_ui(ui, |ui| {
            for cs in &solvers {
                if ui.selectable_label(s.selected_custom_id == cs.solver_id, &cs.name).clicked() {
                    s.selected_custom_id = cs.solver_id.clone();
                    s.custom_param_values.clear();
                    for (k, rng) in &cs.params {
                        s.custom_param_values.insert(k.clone(), 0.5 * (rng[0] + rng[1]));
                    }
                    *changed = true;
                }
            }
        });
    if let Some(cs) = solvers.iter().find(|c| c.solver_id == s.selected_custom_id) {
        let mut keys: Vec<String> = cs.params.keys().cloned().collect();
        keys.sort();
        for k in keys {
            let [lo, hi] = cs.params[&k];
            let v = s.custom_param_values.entry(k.clone()).or_insert(0.5 * (lo + hi));
            *changed |= ui.add(egui::Slider::new(v, lo..=hi).text(&k)).changed();
        }
    }
}

fn short_name(s: &str, max_c: usize) -> String {
    if s.chars().count() <= max_c {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(max_c - 1).collect::<String>())
    }
}
