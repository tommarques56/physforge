//! Panel 4: Live AI Training Monitor (egui_plot Loss & PDE Residual Curves) + Custom Model Library.

use eframe::egui;
use egui_plot::{Legend, Line, Plot, PlotPoints};

use crate::protocol::EngineCommand;
use crate::state::{PhysicsMode, PhysForgeState, RibbonTab};

pub fn show(ui: &mut egui::Ui, s: &mut PhysForgeState) {
    egui::ScrollArea::vertical().show(ui, |ui| {
        ui.heading("Moniteur d'Entraînement IA Temps Réel");
        ui.add_space(4.0);

        let tr = &s.trainer;
        ui.horizontal(|ui| {
            ui.label(format!("Statut : {}", if tr.state.is_empty() { "idle" } else { &tr.state }));
            if tr.state == "running" {
                if ui.button("⏹ Arrêter").clicked() {
                    s.bridge.send(EngineCommand::StopTrainer);
                }
            }
        });

        if !tr.stage.is_empty() {
            ui.add(egui::ProgressBar::new(tr.progress).show_percentage().text(&tr.stage));
        }

        if tr.epoch > 0 || tr.state == "done" {
            egui::Grid::new("tr_stats").num_columns(2).striped(true).show(ui, |ui| {
                ui.label("Solveur"); ui.strong(&tr.name); ui.end_row();
                ui.label("Stratégie"); ui.strong(&tr.strategy); ui.end_row();
                ui.label("Époque"); ui.strong(format!("{} / {}", tr.epoch, tr.total_epochs)); ui.end_row();
                ui.label("Loss totale"); ui.strong(format!("{:.5}", tr.last_loss)); ui.end_row();
                ui.label("Résidu EDP ||R(u)||"); ui.strong(format!("{:.5}", tr.last_pde_res)); ui.end_row();
                if tr.last_data_l2 > 0.0 {
                    ui.label("Erreur L2 Data"); ui.strong(format!("{:.2} %", tr.last_data_l2)); ui.end_row();
                }
                ui.label("Temps / ETA"); ui.strong(format!("{:.1}s / ETA {:.1}s", tr.elapsed_sec, tr.eta_sec)); ui.end_row();
                if tr.speedup > 0.0 {
                    ui.label("Accélération IA vs Num");
                    ui.colored_label(
                        egui::Color32::from_rgb(21, 128, 61),
                        format!("×{:.0} ({:.2} ms vs {:.0} ms)", tr.speedup, tr.ai_ms, tr.numerical_ms),
                    );
                    ui.end_row();
                }
            });

            // Live egui_plot Loss & PDE Residual curves
            if !tr.history.epoch.is_empty() {
                ui.add_space(6.0);
                let loss_pts: PlotPoints = tr.history.epoch.iter().zip(&tr.history.loss).map(|(&x, &y)| [x, y]).collect();
                let pde_pts: PlotPoints = tr.history.epoch.iter().zip(&tr.history.pde_res).map(|(&x, &y)| [x, y]).collect();

                Plot::new("training_loss_plot")
                    .height(170.0)
                    .legend(Legend::default())
                    .show(ui, |plot_ui| {
                        plot_ui.line(Line::new(loss_pts).name("Total Loss"));
                        plot_ui.line(Line::new(pde_pts).name("Résidu EDP RMS"));
                    });
            }
        }

        ui.separator();
        ui.heading("Bibliothèque de Modèles IA Entraînés");
        ui.add_space(4.0);

        if let Some(h) = &s.health {
            egui::Grid::new("builtin_lib").num_columns(3).striped(true).show(ui, |ui| {
                ui.strong("Modèle"); ui.strong("Statut"); ui.strong("Vitesse"); ui.end_row();
                ui.label("Fluides NS 3D (Vent/Eau)");
                ui.colored_label(egui::Color32::from_rgb(21, 128, 61), "PI-TFNO Prêt");
                ui.label("~6 ms (×651)");
                ui.end_row();

                ui.label("Thermique 3D (Cond+Conv)");
                if h.thermal_ai_ready {
                    ui.colored_label(egui::Color32::from_rgb(21, 128, 61), "PI-TFNO Prêt");
                } else {
                    ui.colored_label(egui::Color32::from_rgb(180, 83, 9), "Numérique GPU");
                }
                ui.label("~6 ms");
                ui.end_row();

                ui.label("Structure 3D (Flexion/VM)");
                if h.structural_ai_ready {
                    ui.colored_label(egui::Color32::from_rgb(21, 128, 61), "PI-TFNO Prêt");
                } else {
                    ui.colored_label(egui::Color32::from_rgb(180, 83, 9), "FEM PCG GPU");
                }
                ui.label("~6 ms");
                ui.end_row();
            });
        }

        ui.add_space(8.0);
        ui.strong(format!("Solveurs Custom créés ({})", s.custom_solvers.len()));
        let customs = s.custom_solvers.clone();
        for cs in &customs {
            egui::Frame::NONE
                .fill(egui::Color32::from_rgb(248, 250, 252))
                .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(203, 213, 225)))
                .corner_radius(5.0)
                .inner_margin(8.0)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.strong(&cs.name);
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.button("Utiliser ▶").clicked() {
                                s.mode = PhysicsMode::Custom;
                                s.ribbon_tab = RibbonTab::Simulation;
                                s.selected_custom_id = cs.solver_id.clone();
                                s.custom_param_values.clear();
                                for (k, rng) in &cs.params {
                                    s.custom_param_values.insert(k.clone(), 0.5 * (rng[0] + rng[1]));
                                }
                                s.request_solve();
                            }
                        });
                    });
                    ui.small(format!("EDP: {}", cs.equation));
                    ui.small(format!(
                        "Stratégie: {} | IA: {:.2} ms vs Num: {:.0} ms (×{:.0})",
                        cs.strategy, cs.ai_ms, cs.numerical_ms, cs.speedup
                    ));
                });
            ui.add_space(4.0);
        }
    });
}
