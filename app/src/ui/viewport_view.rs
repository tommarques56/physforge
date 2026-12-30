//! Clean, unobstructed 80% 3D Engineering Viewport (SolidWorks RealView / ANSYS style)
//! with minimal floating KPI summary card and scientific Colorbar legend.

use eframe::egui;

use crate::mesh_loader::Colormap;
use crate::state::PhysForgeState;
use crate::viewport_3d::ViewportCallback;

pub fn show(ui: &mut egui::Ui, s: &mut PhysForgeState, dt: f32, time_sec: f32) {
    let avail = ui.available_size();
    let (rect, response) = ui.allocate_exact_size(avail, egui::Sense::drag());
    s.camera.handle_input(&response, ui);

    // Iconic SolidWorks / ANSYS Light Studio gradient backdrop (soft cool sky -> clean studio white)
    let mut mesh = egui::Mesh::default();
    let top_col = egui::Color32::from_rgb(214, 226, 240);
    let bot_col = egui::Color32::from_rgb(248, 250, 253);
    mesh.colored_vertex(rect.left_top(), top_col);
    mesh.colored_vertex(rect.right_top(), top_col);
    mesh.colored_vertex(rect.right_bottom(), bot_col);
    mesh.colored_vertex(rect.left_bottom(), bot_col);
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(0, 2, 3);
    ui.painter().add(egui::Shape::mesh(mesh));

    let aspect = (rect.width() / rect.height().max(1.0)).max(0.1);
    let ppp = ui.ctx().pixels_per_point();
    let vp_px = ((rect.width() * ppp) as u32, (rect.height() * ppp) as u32);

    let cb = ViewportCallback {
        shared: s.vp_shared.clone(),
        view_proj: s.camera.view_proj(aspect),
        eye_pos: s.camera.eye_pos(),
        dt,
        time_sec,
        vp_px,
    };
    ui.painter().add(eframe::egui_wgpu::Callback::new_paint_callback(rect, cb));

    // Minimal floating KPI readout card (top-right corner, SolidWorks Simulation style)
    if let Some(f) = &s.current_field {
        let mut rows: Vec<(&str, String)> = Vec::new();
        rows.push(("Inférence IA", format!("{:.1} ms (B={})", f.ms_per_frame, f.batch_size)));
        if let Some(v) = f.meta.get("drag_n").and_then(|x| x.as_f64()) {
            rows.push(("Traînée Fx", format!("{v:.1} N")));
        }
        if let Some(v) = f.meta.get("dp_pa").and_then(|x| x.as_f64()) {
            rows.push(("Perte ΔP", format!("{v:.1} Pa")));
        }
        if let Some(v) = f.meta.get("max_vm_mpa").and_then(|x| x.as_f64()) {
            rows.push(("Von Mises max", format!("{v:.1} MPa")));
        }
        if let Some(v) = f.meta.get("max_disp_mm").and_then(|x| x.as_f64()) {
            rows.push(("Flexion max", format!("{v:.3} mm")));
        }
        if let Some(v) = f.meta.get("safety_factor").and_then(|x| x.as_f64()) {
            rows.push(("Sécurité SF", format!("{v:.2}")));
        }
        if let Some(v) = f.meta.get("t_max_c").and_then(|x| x.as_f64()) {
            rows.push(("Température max", format!("{v:.1} °C")));
        }
        if let Some(v) = f.meta.get("u_max").and_then(|x| x.as_f64()) {
            rows.push(("Champ u max", format!("{v:.4}")));
        }

        let card_w = 195.0;
        let card_h = 28.0 + rows.len() as f32 * 18.0;
        let card_rect = egui::Rect::from_min_size(
            rect.right_top() + egui::vec2(-card_w - 14.0, 14.0),
            egui::vec2(card_w, card_h),
        );
        ui.painter().rect(
            card_rect,
            6.0,
            egui::Color32::from_rgba_unmultiplied(255, 255, 255, 236),
            egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(203, 213, 225)),
            egui::StrokeKind::Inside,
        );
        ui.painter().text(
            card_rect.left_top() + egui::vec2(10.0, 11.0),
            egui::Align2::LEFT_CENTER,
            s.mode.label(),
            egui::FontId::proportional(11.0),
            egui::Color32::from_rgb(29, 78, 216),
        );
        for (i, (k, val)) in rows.iter().enumerate() {
            let y = card_rect.top() + 28.0 + i as f32 * 18.0;
            ui.painter().text(
                egui::pos2(card_rect.left() + 10.0, y),
                egui::Align2::LEFT_CENTER,
                *k,
                egui::FontId::proportional(11.0),
                egui::Color32::from_rgb(71, 85, 105),
            );
            ui.painter().text(
                egui::pos2(card_rect.right() - 10.0, y),
                egui::Align2::RIGHT_CENTER,
                val,
                egui::FontId::monospace(11.0),
                egui::Color32::from_rgb(15, 23, 42),
            );
        }

        // Clean Scientific Colorbar Legend (bottom-right corner, ANSYS / SolidWorks style)
        let ch_idx = s.active_surface_channel(f).unwrap_or_else(|| s.active_slice_channel(f));
        let ch_name = f.channel_names.get(ch_idx).map(|x| x.as_str()).unwrap_or("champ");
        let (mn, mx) = f.channel_minmax(ch_idx);
        let (title, cmap) = match ch_name {
            "von_mises_mpa" => ("Contrainte Von Mises (MPa)", s.colormap),
            "disp_mm" => ("Déplacement (mm)", s.colormap),
            "temperature_c" => ("Température (°C)", Colormap::Inferno),
            "pressure_pa" => ("Pression (Pa)", Colormap::RdBu),
            "ux" => ("Vitesse Ux (m/s)", s.colormap),
            _ => ("Champ EDP (u)", s.colormap),
        };

        let leg_w = 210.0;
        let leg_h = 46.0;
        let leg_rect = egui::Rect::from_min_size(
            rect.right_bottom() + egui::vec2(-leg_w - 14.0, -leg_h - 14.0),
            egui::vec2(leg_w, leg_h),
        );
        ui.painter().rect(
            leg_rect,
            6.0,
            egui::Color32::from_rgba_unmultiplied(255, 255, 255, 236),
            egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(203, 213, 225)),
            egui::StrokeKind::Inside,
        );
        ui.painter().text(
            leg_rect.left_top() + egui::vec2(10.0, 10.0),
            egui::Align2::LEFT_CENTER,
            title,
            egui::FontId::proportional(10.5),
            egui::Color32::from_rgb(15, 23, 42),
        );
        // Gradient bar segments
        let bar_x0 = leg_rect.left() + 10.0;
        let bar_w = leg_w - 20.0;
        let bar_y = leg_rect.top() + 19.0;
        let steps = 32;
        for step in 0..steps {
            let t = step as f32 / (steps - 1) as f32;
            let rgb = cmap.sample(t);
            let x0 = bar_x0 + (step as f32 / steps as f32) * bar_w;
            let x1 = bar_x0 + ((step + 1) as f32 / steps as f32) * bar_w + 0.5;
            ui.painter().rect_filled(
                egui::Rect::from_min_max(egui::pos2(x0, bar_y), egui::pos2(x1, bar_y + 9.0)),
                0.0,
                egui::Color32::from_rgb((rgb[0] * 255.0) as u8, (rgb[1] * 255.0) as u8, (rgb[2] * 255.0) as u8),
            );
        }
        ui.painter().text(
            egui::pos2(bar_x0, bar_y + 18.0),
            egui::Align2::LEFT_CENTER,
            format!("{mn:.2}"),
            egui::FontId::monospace(10.0),
            egui::Color32::from_rgb(51, 65, 85),
        );
        ui.painter().text(
            egui::pos2(bar_x0 + bar_w, bar_y + 18.0),
            egui::Align2::RIGHT_CENTER,
            format!("{mx:.2}"),
            egui::FontId::monospace(10.0),
            egui::Color32::from_rgb(51, 65, 85),
        );
    }

    // Subtle navigation hint bottom-left
    ui.painter().text(
        rect.left_bottom() + egui::vec2(12.0, -16.0),
        egui::Align2::LEFT_CENTER,
        "Orbite: Clic Gauche  •  Pan: Clic Droit  •  Zoom: Molette",
        egui::FontId::proportional(11.0),
        egui::Color32::from_rgb(71, 85, 105),
    );
}
