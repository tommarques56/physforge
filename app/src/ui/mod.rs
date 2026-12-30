//! PhysForge CAE — SolidWorks / ANSYS Enterprise UI Workspace Orchestrator.

pub mod benchmark_panel;
pub mod equation_panel;
pub mod feature_tree;
pub mod ribbon;
pub mod trainer_panel;
pub mod viewport_view;

use eframe::egui;

use crate::state::{PhysForgeState, RibbonTab};

pub fn show_workspace(ctx: &egui::Context, s: &mut PhysForgeState, dt: f32, time_sec: f32, fps: f32) {
    // 1. Top CommandManager Ribbon (Tabs + Contextual Commands)
    ribbon::show(ctx, s);

    // 2. Clean Bottom Engineering Status Bar (SolidWorks Light)
    egui::TopBottomPanel::bottom("status_bar")
        .exact_height(24.0)
        .frame(
            egui::Frame::NONE
                .fill(egui::Color32::from_rgb(241, 245, 249))
                .inner_margin(egui::Margin::symmetric(12, 3))
                .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(203, 213, 225))),
        )
        .show(ctx, |ui| {
            ui.horizontal_centered(|ui| {
                ui.label(
                    egui::RichText::new(&s.status_banner)
                        .size(11.0)
                        .color(egui::Color32::from_rgb(51, 65, 85)),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new(format!("{fps:.0} FPS"))
                            .size(11.0)
                            .strong()
                            .color(egui::Color32::from_rgb(15, 23, 42)),
                    );
                    ui.separator();
                    ui.label(
                        egui::RichText::new(format!(
                            "Particules GPU: {}",
                            if s.particles_enabled { s.particle_count } else { 0 }
                        ))
                        .size(11.0)
                        .color(egui::Color32::from_rgb(71, 85, 105)),
                    );
                    ui.separator();
                    ui.label(
                        egui::RichText::new(format!(
                            "Maillage: {} ({} tris)",
                            s.active_mesh.name,
                            s.active_mesh.triangle_count()
                        ))
                        .size(11.0)
                        .color(egui::Color32::from_rgb(71, 85, 105)),
                    );
                });
            });
        });

    // 3. Single Left FeatureManager + PropertyManager Sidebar (for 3D CAD/Sim tabs)
    let is_3d_tab = matches!(
        s.ribbon_tab,
        RibbonTab::Model | RibbonTab::Simulation | RibbonTab::Results
    );
    if is_3d_tab {
        feature_tree::show(ctx, s);
    }

    // 4. Main Central Area (~80% Light Studio Viewport 3D OR dedicated spacious Studio EDP / Benchmark)
    egui::CentralPanel::default()
        .frame(egui::Frame::NONE.fill(egui::Color32::from_rgb(235, 240, 247)))
        .show(ctx, |ui| match s.ribbon_tab {
            RibbonTab::Model | RibbonTab::Simulation | RibbonTab::Results => {
                viewport_view::show(ui, s, dt, time_sec);
            }
            RibbonTab::EquationStudio => {
                egui::Frame::NONE.inner_margin(egui::Margin::same(16)).show(ui, |ui| {
                    ui.columns(2, |cols| {
                        egui::Frame::NONE
                            .fill(egui::Color32::WHITE)
                            .corner_radius(6.0)
                            .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(203, 213, 225)))
                            .inner_margin(egui::Margin::same(14))
                            .show(&mut cols[0], |ui| equation_panel::show(ui, s));
                        egui::Frame::NONE
                            .fill(egui::Color32::WHITE)
                            .corner_radius(6.0)
                            .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(203, 213, 225)))
                            .inner_margin(egui::Margin::same(14))
                            .show(&mut cols[1], |ui| trainer_panel::show(ui, s));
                    });
                });
            }
            RibbonTab::Benchmark => {
                egui::Frame::NONE.inner_margin(egui::Margin::same(18)).show(ui, |ui| {
                    egui::Frame::NONE
                        .fill(egui::Color32::WHITE)
                        .corner_radius(6.0)
                        .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(203, 213, 225)))
                        .inner_margin(egui::Margin::same(16))
                        .show(ui, |ui| benchmark_panel::show(ui, s));
                });
            }
        });
}
