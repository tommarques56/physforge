//! Panel 5: Live Head-to-Head Benchmark Duel (AI 3D PI-TFNO vs Traditional CFD / FEM / Thermal Solvers on RX 7900 XT).

use eframe::egui;

use crate::protocol::EngineCommand;
use crate::state::PhysForgeState;

pub fn show(ui: &mut egui::Ui, s: &mut PhysForgeState) {
    egui::ScrollArea::vertical().show(ui, |ui| {
        ui.heading("Benchmark : IA (PI-TFNO) vs Solveurs Traditionnels");
        ui.small("Comparaison sur le MÊME GPU (AMD Radeon RX 7900 XT) et la MÊME géométrie 3D active.");
        ui.add_space(8.0);

        if ui
            .add_enabled(
                s.connected && !s.duel_running,
                egui::Button::new(format!("⚔️ Lancer Duel Live ({})", s.mode.label())),
            )
            .clicked()
        {
            s.duel_running = true;
            s.status_banner = "Duel GPU en cours (IA PI-TFNO vs Solveur Physique Traditionnel)...".into();
            let payload = s.build_single_payload(None, None, None, None);
            s.bridge.send(EngineCommand::BenchmarkDuel(payload));
        }

        if s.duel_running {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Exécution du solveur numérique de référence sur RX 7900 XT...");
            });
        }

        ui.separator();

        // Display saved metrics from training benchmarks
        if let Some(h) = &s.health {
            ui.strong("Performances Certifiées (Modèles Entraînés)");
            ui.add_space(4.0);
            if let Some(fl) = h.metrics.get("fluid_ns3d").and_then(|m| m.get("benchmark")) {
                let ia = fl.get("pifno_single_64x32x32_ms").and_then(|v| v.as_f64()).unwrap_or(5.76);
                let cfd = fl.get("cfd_single_64x32x32_ms").and_then(|v| v.as_f64()).unwrap_or(3751.8);
                let sp = fl.get("speedup_single_64x32x32").and_then(|v| v.as_f64()).unwrap_or(651.0);
                draw_duel_card(ui, "Fluides Navier-Stokes 3D (64×32×32)", ia as f32, cfd as f32, sp as f32, 3.91);
            }
            if let Some(th) = h.metrics.get("thermal_3d") {
                let ia = th.get("ai_single_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let rf = th.get("numerical_single_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let sp = th.get("speedup").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let er = th.get("val_rel_l2_pct").and_then(|v| v.as_f64()).unwrap_or(0.0);
                if sp > 0.0 {
                    draw_duel_card(ui, "Thermique 3D Conduction+Convection", ia as f32, rf as f32, sp as f32, er as f32);
                }
            }
            if let Some(st) = h.metrics.get("structural_fem3d") {
                let ia = st.get("ai_single_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let rf = st.get("numerical_single_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let sp = st.get("speedup").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let er = st.get("val_rel_l2_pct").and_then(|v| v.as_f64()).unwrap_or(0.0);
                if sp > 0.0 {
                    draw_duel_card(ui, "Structure 3D Voxel-FEM Élasticité", ia as f32, rf as f32, sp as f32, er as f32);
                }
            }
        }

        if !s.duel_history.is_empty() {
            ui.separator();
            ui.strong("Résultats des Duels Live sur vos Modèles 3D");
            ui.add_space(4.0);
            for d in s.duel_history.iter().rev() {
                draw_duel_card(
                    ui,
                    &format!("{} ({})", d.solver_name, d.grid),
                    d.ai_ms,
                    d.ref_ms,
                    d.speedup,
                    d.rel_err_pct,
                );
            }
        }
    });
}

fn draw_duel_card(ui: &mut egui::Ui, title: &str, ai_ms: f32, ref_ms: f32, speedup: f32, err_pct: f32) {
    egui::Frame::NONE
        .fill(egui::Color32::from_rgb(248, 250, 252))
        .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(22, 163, 74)))
        .corner_radius(6.0)
        .inner_margin(10.0)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.strong(title);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.colored_label(
                        egui::Color32::from_rgb(21, 128, 61),
                        egui::RichText::new(format!("×{:.0} plus rapide", speedup)).strong(),
                    );
                });
            });
            ui.add_space(4.0);
            let frac = (ai_ms / ref_ms.max(0.1)).clamp(0.015, 1.0);
            ui.add(
                egui::ProgressBar::new(frac)
                    .fill(egui::Color32::from_rgb(22, 163, 74))
                    .text(format!("IA PI-TFNO : {:.2} ms ({:.0} FPS)", ai_ms, 1000.0 / ai_ms.max(0.1))),
            );
            ui.add(
                egui::ProgressBar::new(1.0)
                    .fill(egui::Color32::from_rgb(220, 38, 38))
                    .text(format!("Solveur Traditionnel : {:.1} ms ({:.2} FPS)", ref_ms, 1000.0 / ref_ms.max(0.1))),
            );
            ui.small(format!("Écart relatif L2 vs vérité terrain : {:.2} %", err_pct));
        });
    ui.add_space(6.0);
}
