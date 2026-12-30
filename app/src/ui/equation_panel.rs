//! Panel 3: Symbolic Equation-to-Solver Studio (SymPy -> GPU PDE Compiler -> Hybrid & Pure-PINN PI-TFNO).

use eframe::egui;
use serde_json::{json, Value};

use crate::protocol::EngineCommand;
use crate::state::PhysForgeState;

pub fn show(ui: &mut egui::Ui, s: &mut PhysForgeState) {
    egui::ScrollArea::vertical().show(ui, |ui| {
        ui.heading("Studio d'Équations → Générateur de Solveur IA");
        ui.small("Saisissez n'importe quelle EDP 3D : SymPy compile automatiquement le résidu physique différentiable + un solveur numérique GPU + entraîne votre modèle 3D PI-TFNO.");
        ui.add_space(6.0);

        // Built-in PDE presets
        if !s.eq_presets.is_empty() {
            ui.strong("Modèles d'Équations Prêts à l'Emploi");
            let presets = s.eq_presets.clone();
            ui.horizontal_wrapped(|ui| {
                for p in &presets {
                    if ui.button(&p.name).on_hover_text(&p.description).clicked() {
                        s.eq_editor.solver_id = p.id.clone();
                        s.eq_editor.name = p.name.clone();
                        s.eq_editor.equation = p.equation.clone();
                        s.eq_editor.params_json = serde_json::to_string(&p.params).unwrap_or_default();
                        s.eq_editor.bc = p.bc.clone();
                    }
                }
            });
            ui.separator();
        }

        ui.label("Identifiant du solveur (fichier .pt) :");
        ui.text_edit_singleline(&mut s.eq_editor.solver_id);

        ui.label("Nom d'affichage :");
        ui.text_edit_singleline(&mut s.eq_editor.name);

        ui.add_space(4.0);
        ui.strong("Équation aux Dérivées Partielles 3D  R(u) = 0 :");
        ui.small("Opérateurs : laplacian(u), dx(u), dy(u), dz(u), dxx(u), dyy(u), dzz(u), grad_sq(u), sin, cos, exp, tanh  |  Champs : u, solid, fluid, sdf, x, y, z");
        ui.add(
            egui::TextEdit::multiline(&mut s.eq_editor.equation)
                .desired_rows(3)
                .desired_width(f32::INFINITY)
                .code_editor(),
        );

        ui.add_space(4.0);
        ui.label("Plages des paramètres physiques (JSON : {\"nom\": [min, max]}) :");
        ui.add(
            egui::TextEdit::multiline(&mut s.eq_editor.params_json)
                .desired_rows(2)
                .desired_width(f32::INFINITY)
                .code_editor(),
        );

        ui.add_space(6.0);
        ui.strong("Stratégie d'Entraînement IA (sur votre RX 7900 XT)");
        ui.horizontal(|ui| {
            ui.selectable_value(&mut s.eq_editor.strategy, "hybrid".into(), "Hybride (Solveur GPU + PI-TFNO)");
            ui.selectable_value(&mut s.eq_editor.strategy, "pure_pinn".into(), "PINN Pur (Loss EDP seule)");
            ui.selectable_value(&mut s.eq_editor.strategy, "both".into(), "Renforcé (Data + Fort Résidu EDP)");
        });

        ui.add(egui::Slider::new(&mut s.eq_editor.epochs, 15..=150).text("Époques PI-TFNO"));
        ui.add(egui::Slider::new(&mut s.eq_editor.n_samples, 16..=128).text("Nb géométries 3D"));

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui.button("✓ Compiler & Vérifier l'EDP (SymPy)").clicked() {
                match serde_json::from_str::<Value>(&s.eq_editor.params_json) {
                    Ok(params) => {
                        s.bridge.send(EngineCommand::ValidateEquation(json!({
                            "equation": s.eq_editor.equation,
                            "params": params,
                        })));
                    }
                    Err(e) => {
                        s.eq_editor.validation_ok = false;
                        s.eq_editor.validation_msg = format!("JSON paramètres invalide: {e}");
                    }
                }
            }

            let busy = s.trainer.state == "running";
            if ui
                .add_enabled(!busy, egui::Button::new("🚀 Générer & Entraîner le Solveur IA"))
                .clicked()
            {
                match serde_json::from_str::<Value>(&s.eq_editor.params_json) {
                    Ok(params) => {
                        s.bridge.send(EngineCommand::StartEquationTrain(json!({
                            "solver_id": s.eq_editor.solver_id,
                            "name": s.eq_editor.name,
                            "equation": s.eq_editor.equation,
                            "params": params,
                            "bc": s.eq_editor.bc,
                            "strategy": s.eq_editor.strategy,
                            "epochs": s.eq_editor.epochs,
                            "n_samples": s.eq_editor.n_samples,
                        })));
                    }
                    Err(e) => {
                        s.eq_editor.validation_ok = false;
                        s.eq_editor.validation_msg = format!("JSON paramètres invalide: {e}");
                    }
                }
            }
        });

        ui.add_space(6.0);
        let col = if s.eq_editor.validation_ok {
            egui::Color32::from_rgb(21, 128, 61)
        } else {
            egui::Color32::from_rgb(185, 28, 28)
        };
        ui.colored_label(col, &s.eq_editor.validation_msg);

        if s.trainer.state == "running" {
            ui.add_space(8.0);
            ui.add(egui::ProgressBar::new(s.trainer.progress).show_percentage().text(&s.trainer.stage));
        }
    });
}
