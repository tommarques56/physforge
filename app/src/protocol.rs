#![allow(dead_code)]
//! High-speed Binary IPC & JSON client for the PhysForge Multiphysics Compute Engine.

use serde::Deserialize;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

#[derive(Debug, Clone, Deserialize)]
pub struct EquationPreset {
    pub id: String,
    pub name: String,
    pub equation: String,
    pub params: HashMap<String, [f32; 2]>,
    pub bc: String,
    pub description: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CustomSolverManifest {
    pub solver_id: String,
    pub name: String,
    pub equation: String,
    pub params: HashMap<String, [f32; 2]>,
    #[serde(default)]
    pub strategy: String,
    #[serde(default)]
    pub ai_ms: f32,
    #[serde(default)]
    pub numerical_ms: f32,
    #[serde(default)]
    pub speedup: f32,
    #[serde(default)]
    pub final_pde_res: f32,
    #[serde(default)]
    pub final_data_l2_pct: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CuratedAsset {
    pub asset: String,
    pub label: String,
    #[serde(default)]
    pub category: String,
    #[serde(default)]
    pub triangles: u64,
    #[serde(default)]
    pub size_mb: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SimReadyItem {
    pub asset: String,
    pub category: String,
    pub size_mb: f32,
    pub triangles: u64,
    pub cached: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct TrainerHistory {
    #[serde(default)]
    pub epoch: Vec<f64>,
    #[serde(default)]
    pub loss: Vec<f64>,
    #[serde(default)]
    pub pde_res: Vec<f64>,
    #[serde(default)]
    pub data_l2: Vec<f64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct TrainerStatus {
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub solver_id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub strategy: String,
    #[serde(default)]
    pub equation: String,
    #[serde(default)]
    pub stage: String,
    #[serde(default)]
    pub epoch: u32,
    #[serde(default)]
    pub total_epochs: u32,
    #[serde(default)]
    pub progress: f32,
    #[serde(default)]
    pub elapsed_sec: f32,
    #[serde(default)]
    pub eta_sec: f32,
    #[serde(default)]
    pub last_loss: f32,
    #[serde(default)]
    pub last_pde_res: f32,
    #[serde(default)]
    pub last_data_l2: f32,
    #[serde(default)]
    pub numerical_ms: f32,
    #[serde(default)]
    pub ai_ms: f32,
    #[serde(default)]
    pub speedup: f32,
    #[serde(default)]
    pub error: String,
    #[serde(default)]
    pub history: TrainerHistory,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DuelResult {
    pub mode: String,
    pub solver_name: String,
    pub grid: String,
    pub gpu: String,
    pub ai_ms: f32,
    pub ref_ms: f32,
    pub speedup: f32,
    pub rel_err_pct: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct HealthInfo {
    pub status: String,
    pub gpu: String,
    pub simready_total: usize,
    pub thermal_ai_ready: bool,
    pub structural_ai_ready: bool,
    #[serde(default)]
    pub custom_solvers: Vec<CustomSolverManifest>,
    #[serde(default)]
    pub equation_presets: Vec<EquationPreset>,
    #[serde(default)]
    pub metrics: Value,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PacketHeader {
    pub mode: String,
    pub batch_size: usize,
    pub n_channels: usize,
    pub channel_names: Vec<String>,
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub lx: f32,
    pub ly: f32,
    pub lz: f32,
    pub total_ms: f32,
    pub ms_per_frame: f32,
    pub throughput_fps: f32,
    pub gpu: String,
    pub frames: Vec<Value>,
}

/// Decoded single 3D volumetric multiphysics frame.
#[derive(Debug, Clone)]
pub struct DecodedField {
    pub mode: String,
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub lx: f32,
    pub ly: f32,
    pub lz: f32,
    pub channel_names: Vec<String>,
    /// channels[c][k] where k = (i*ny + j)*nz + k_z
    pub channels: Vec<Vec<f32>>,
    pub solid_mask: Vec<u8>,
    pub meta: Value,
    pub total_ms: f32,
    pub ms_per_frame: f32,
    pub throughput_fps: f32,
    pub batch_size: usize,
    pub gpu: String,
}

impl DecodedField {
    pub fn channel_index(&self, name: &str) -> Option<usize> {
        self.channel_names.iter().position(|n| n == name)
    }

    pub fn sample_trilinear(&self, ch_idx: usize, x: f32, y: f32, z: f32) -> f32 {
        let Some(data) = self.channels.get(ch_idx) else {
            return 0.0;
        };
        if self.nx < 2 || self.ny < 2 || self.nz < 2 {
            return 0.0;
        }
        let fx = ((x / self.lx) * (self.nx - 1) as f32).clamp(0.0, (self.nx - 1) as f32 - 0.001);
        let fy = ((y / self.ly) * (self.ny - 1) as f32).clamp(0.0, (self.ny - 1) as f32 - 0.001);
        let fz = ((z / self.lz) * (self.nz - 1) as f32).clamp(0.0, (self.nz - 1) as f32 - 0.001);
        let ix = fx.floor() as usize;
        let iy = fy.floor() as usize;
        let iz = fz.floor() as usize;
        let tx = fx - ix as f32;
        let ty = fy - iy as f32;
        let tz = fz - iz as f32;

        let nyz = self.ny * self.nz;
        let i000 = ix * nyz + iy * self.nz + iz;
        let c000 = data[i000];
        let c100 = data[i000 + nyz];
        let c010 = data[i000 + self.nz];
        let c110 = data[i000 + nyz + self.nz];
        let c001 = data[i000 + 1];
        let c101 = data[i000 + nyz + 1];
        let c011 = data[i000 + self.nz + 1];
        let c111 = data[i000 + nyz + self.nz + 1];

        let c00 = c000 + (c100 - c000) * tx;
        let c10 = c010 + (c110 - c010) * tx;
        let c01 = c001 + (c101 - c001) * tx;
        let c11 = c011 + (c111 - c011) * tx;
        let c0 = c00 + (c10 - c00) * ty;
        let c1 = c01 + (c11 - c01) * ty;
        c0 + (c1 - c0) * tz
    }

    pub fn channel_minmax(&self, ch_idx: usize) -> (f32, f32) {
        let Some(data) = self.channels.get(ch_idx) else {
            return (0.0, 1.0);
        };
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for &v in data {
            if v < mn { mn = v; }
            if v > mx { mx = v; }
        }
        if !mn.is_finite() || !mx.is_finite() || (mx - mn).abs() < 1e-8 {
            return (0.0, 1.0);
        }
        (mn, mx)
    }
}

pub fn decode_binary_batch(buf: &[u8]) -> Result<Vec<DecodedField>, String> {
    if buf.len() < 4 {
        return Err("Paquet binaire trop court".into());
    }
    let hlen = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    if 4 + hlen > buf.len() {
        return Err("En-tête binaire tronqué".into());
    }
    let hdr: PacketHeader = serde_json::from_slice(&buf[4..4 + hlen])
        .map_err(|e| format!("JSON header invalide: {e}"))?;

    let n_vox = hdr.nx * hdr.ny * hdr.nz;
    let n_ch = hdr.n_channels;
    let q_bytes_len = n_ch * n_vox * 2;
    let frame_bytes = q_bytes_len + n_vox;

    let mut out = Vec::with_capacity(hdr.batch_size);
    for b in 0..hdr.batch_size {
        let off = 4 + hlen + b * frame_bytes;
        if off + frame_bytes > buf.len() {
            return Err(format!("Frame {b} tronquée dans le paquet binaire"));
        }
        let meta = hdr.frames.get(b).cloned().unwrap_or(Value::Null);
        let ch_max_arr: Vec<f32> = meta
            .get("ch_max")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().map(|x| x.as_f64().unwrap_or(1.0) as f32).collect())
            .unwrap_or_else(|| vec![1.0; n_ch]);

        let q_slice = &buf[off..off + q_bytes_len];
        let mut channels = Vec::with_capacity(n_ch);
        for c in 0..n_ch {
            let scale = ch_max_arr.get(c).copied().unwrap_or(1.0) / 32767.0;
            let mut ch = Vec::with_capacity(n_vox);
            let ch_off = c * n_vox * 2;
            for k in 0..n_vox {
                let p = ch_off + k * 2;
                let q = i16::from_le_bytes([q_slice[p], q_slice[p + 1]]);
                ch.push(q as f32 * scale);
            }
            channels.push(ch);
        }
        let solid_mask = buf[off + q_bytes_len..off + frame_bytes].to_vec();

        out.push(DecodedField {
            mode: hdr.mode.clone(),
            nx: hdr.nx,
            ny: hdr.ny,
            nz: hdr.nz,
            lx: hdr.lx,
            ly: hdr.ly,
            lz: hdr.lz,
            channel_names: hdr.channel_names.clone(),
            channels,
            solid_mask,
            meta,
            total_ms: hdr.total_ms,
            ms_per_frame: hdr.ms_per_frame,
            throughput_fps: hdr.throughput_fps,
            batch_size: hdr.batch_size,
            gpu: hdr.gpu.clone(),
        });
    }
    Ok(out)
}

#[derive(Debug)]
pub enum EngineCommand {
    Health,
    CuratedAssets,
    SearchSimReady(String),
    DownloadGlb(String),
    RegisterMesh { asset_id: String, points_xyz: Vec<f32> },
    Solve { payload: Value, is_sweep: bool },
    BenchmarkDuel(Value),
    ValidateEquation(Value),
    StartEquationTrain(Value),
    PollTrainer,
    StopTrainer,
}

#[derive(Debug)]
pub enum EngineEvent {
    Health(Result<HealthInfo, String>),
    CuratedAssets(Result<Vec<CuratedAsset>, String>),
    SimReadyResults(Result<Vec<SimReadyItem>, String>),
    GlbDownloaded { asset_id: String, bytes: Result<Vec<u8>, String> },
    MeshRegistered { asset_id: String, result: Result<Value, String> },
    Solved { frames: Result<Vec<DecodedField>, String>, is_sweep: bool },
    DuelDone(Result<DuelResult, String>),
    EquationValidated(Result<Value, String>),
    TrainerStatus(Result<TrainerStatus, String>),
}

/// Non-blocking IPC worker bridge so the native Rust 60-144 FPS UI never stalls.
pub struct EngineBridge {
    tx: Sender<EngineCommand>,
    rx: Receiver<EngineEvent>,
}

impl EngineBridge {
    pub fn spawn(base_url: String) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<EngineCommand>();
        let (ev_tx, ev_rx) = mpsc::channel::<EngineEvent>();

        thread::spawn(move || {
            let agent = ureq::AgentBuilder::new()
                .timeout_connect(std::time::Duration::from_secs(4))
                .timeout(std::time::Duration::from_secs(60))
                .build();

            while let Ok(cmd) = cmd_rx.recv() {
                let ev = match cmd {
                    EngineCommand::Health => {
                        let url = format!("{base_url}/api/health");
                        let res = agent.get(&url).call()
                            .map_err(|e| format!("{e}"))
                            .and_then(|r| r.into_json::<HealthInfo>().map_err(|e| format!("{e}")));
                        EngineEvent::Health(res)
                    }
                    EngineCommand::CuratedAssets => {
                        let url = format!("{base_url}/api/assets/curated");
                        let res = agent.get(&url).call()
                            .map_err(|e| format!("{e}"))
                            .and_then(|r| r.into_json::<Value>().map_err(|e| format!("{e}")))
                            .and_then(|v| serde_json::from_value::<Vec<CuratedAsset>>(v["items"].clone()).map_err(|e| format!("{e}")));
                        EngineEvent::CuratedAssets(res)
                    }
                    EngineCommand::SearchSimReady(q) => {
                        let url = format!("{base_url}/api/assets/search?q={}&limit=30", url_encode(&q));
                        let res = agent.get(&url).call()
                            .map_err(|e| format!("{e}"))
                            .and_then(|r| r.into_json::<Value>().map_err(|e| format!("{e}")))
                            .and_then(|v| serde_json::from_value::<Vec<SimReadyItem>>(v["items"].clone()).map_err(|e| format!("{e}")));
                        EngineEvent::SimReadyResults(res)
                    }
                    EngineCommand::DownloadGlb(asset_id) => {
                        let url = format!("{base_url}/api/assets/glb/{}", url_encode(&asset_id));
                        let bytes = agent.get(&url).call()
                            .map_err(|e| format!("{e}"))
                            .and_then(|r| {
                                let mut buf = Vec::new();
                                std::io::Read::read_to_end(&mut r.into_reader(), &mut buf).map_err(|e| format!("{e}"))?;
                                Ok(buf)
                            });
                        EngineEvent::GlbDownloaded { asset_id, bytes }
                    }
                    EngineCommand::RegisterMesh { asset_id, points_xyz } => {
                        let url = format!("{base_url}/api/assets/register_mesh?asset={}", url_encode(&asset_id));
                        let raw: &[u8] = bytemuck::cast_slice(&points_xyz);
                        let result = agent.post(&url)
                            .set("Content-Type", "application/octet-stream")
                            .send_bytes(raw)
                            .map_err(|e| format!("{e}"))
                            .and_then(|r| r.into_json::<Value>().map_err(|e| format!("{e}")));
                        EngineEvent::MeshRegistered { asset_id, result }
                    }
                    EngineCommand::Solve { payload, is_sweep } => {
                        let url = format!("{base_url}/api/solve");
                        let frames = agent.post(&url)
                            .send_json(payload)
                            .map_err(|e| format!("{e}"))
                            .and_then(|r| {
                                let mut buf = Vec::new();
                                std::io::Read::read_to_end(&mut r.into_reader(), &mut buf).map_err(|e| format!("{e}"))?;
                                decode_binary_batch(&buf)
                            });
                        EngineEvent::Solved { frames, is_sweep }
                    }
                    EngineCommand::BenchmarkDuel(payload) => {
                        let url = format!("{base_url}/api/benchmark/duel");
                        let res = agent.post(&url)
                            .send_json(payload)
                            .map_err(|e| format!("{e}"))
                            .and_then(|r| r.into_json::<DuelResult>().map_err(|e| format!("{e}")));
                        EngineEvent::DuelDone(res)
                    }
                    EngineCommand::ValidateEquation(payload) => {
                        let url = format!("{base_url}/api/equation/validate");
                        let res = match agent.post(&url).send_json(payload) {
                            Ok(r) => r.into_json::<Value>().map_err(|e| format!("{e}")),
                            Err(ureq::Error::Status(_, r)) => r.into_json::<Value>().map_err(|e| format!("{e}")),
                            Err(e) => Err(format!("{e}")),
                        };
                        EngineEvent::EquationValidated(res)
                    }
                    EngineCommand::StartEquationTrain(payload) => {
                        let url = format!("{base_url}/api/equation/train");
                        let res = match agent.post(&url).send_json(payload) {
                            Ok(r) => r.into_json::<TrainerStatus>().map_err(|e| format!("{e}")),
                            Err(ureq::Error::Status(_, r)) => Err(r.into_string().unwrap_or_else(|_| "Erreur 400".into())),
                            Err(e) => Err(format!("{e}")),
                        };
                        EngineEvent::TrainerStatus(res)
                    }
                    EngineCommand::PollTrainer => {
                        let url = format!("{base_url}/api/trainer/status");
                        let res = agent.get(&url).call()
                            .map_err(|e| format!("{e}"))
                            .and_then(|r| r.into_json::<TrainerStatus>().map_err(|e| format!("{e}")));
                        EngineEvent::TrainerStatus(res)
                    }
                    EngineCommand::StopTrainer => {
                        let url = format!("{base_url}/api/trainer/stop");
                        let _ = agent.post(&url).call();
                        let url2 = format!("{base_url}/api/trainer/status");
                        let res = agent.get(&url2).call()
                            .map_err(|e| format!("{e}"))
                            .and_then(|r| r.into_json::<TrainerStatus>().map_err(|e| format!("{e}")));
                        EngineEvent::TrainerStatus(res)
                    }
                };
                if ev_tx.send(ev).is_err() {
                    break;
                }
            }
        });

        Self { tx: cmd_tx, rx: ev_rx }
    }

    pub fn send(&self, cmd: EngineCommand) {
        let _ = self.tx.send(cmd);
    }

    pub fn try_recv(&self) -> Option<EngineEvent> {
        self.rx.try_recv().ok()
    }
}

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else if b == b' ' {
            out.push_str("%20");
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}
