//! Native wgpu (DirectX 12 / Vulkan) 3D Engineering Viewport inside egui.
//! Renders:
//!   - 3D CAD Mesh with real-time structural deformation & surface scalar colormap + wireframe
//!   - Movable 3D Volumetric Cut-Plane Slice (X / Y / Z axis)
//!   - Domain bounding box, floor grid, coordinate axes, wind/force arrows
//!   - WGSL GPU Compute Shader Particle System (2,000 -> 200,000 RK2 streamlines with exact SDF sliding!)

use bytemuck::{Pod, Zeroable};
use eframe::egui;
use eframe::egui_wgpu::{self, wgpu};
use glam::{Mat4, Vec3};
use std::sync::{Arc, Mutex};

use crate::mesh_loader::MeshVertex;

pub const MAX_GPU_PARTICLES: u32 = 200_000;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    eye_pos: [f32; 4],
    light_dir: [f32; 4],
    flags: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct LineVertex {
    pub pos: [f32; 3],
    pub _pad: f32,
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct SliceVertex {
    pos: [f32; 3],
    uv: [f32; 2],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct SimParams {
    dims: [u32; 4],   // nx, ny, nz, particle_count
    domain: [f32; 4], // lx, ly, lz, vmax
    step: [f32; 4],   // dt, time, speed_mul, streak_len
    extra: [f32; 4],  // opacity, enabled, 0, 0
}

#[derive(Clone, Debug)]
pub struct OrbitCamera {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub target: Vec3,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            yaw: 0.42,
            pitch: 0.45,
            distance: 2.55,
            target: Vec3::new(-0.06, 0.0, 0.0),
        }
    }
}

impl OrbitCamera {
    pub fn eye_pos(&self) -> Vec3 {
        let cp = self.pitch.cos();
        self.target
            + Vec3::new(
                self.distance * cp * self.yaw.sin(),
                self.distance * self.pitch.sin(),
                self.distance * cp * self.yaw.cos(),
            )
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let eye = self.eye_pos();
        let view = Mat4::look_at_rh(eye, self.target, Vec3::Y);
        let proj = Mat4::perspective_rh(44.0_f32.to_radians(), aspect.max(0.1), 0.05, 40.0);
        proj * view
    }

    pub fn handle_input(&mut self, response: &egui::Response, ui: &egui::Ui) {
        if response.dragged_by(egui::PointerButton::Primary) {
            let d = response.drag_delta();
            self.yaw -= d.x * 0.008;
            self.pitch = (self.pitch + d.y * 0.008).clamp(-1.45, 1.45);
        }
        if response.dragged_by(egui::PointerButton::Secondary)
            || response.dragged_by(egui::PointerButton::Middle)
        {
            let d = response.drag_delta();
            let eye = self.eye_pos();
            let fwd = (self.target - eye).normalize_or_zero();
            let right = fwd.cross(Vec3::Y).normalize_or_zero();
            let up = right.cross(fwd).normalize_or_zero();
            let pan_speed = self.distance * 0.0018;
            self.target -= right * (d.x * pan_speed);
            self.target += up * (d.y * pan_speed);
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.01 {
                self.distance = (self.distance * (1.0 - scroll * 0.0015)).clamp(0.45, 10.0);
            }
        }
    }
}

/// CPU-side staging data pushed cleanly to GPU inside `prepare()`.
#[derive(Default)]
pub struct ViewportShared {
    pub mesh_verts: Vec<MeshVertex>,
    pub mesh_indices: Vec<u32>,
    pub mesh_dirty: bool,
    pub show_wireframe: bool,

    pub slice_rgba: Vec<u8>,
    pub slice_w: u32,
    pub slice_h: u32,
    pub slice_quad: [f32; 20], // 4 * (xyz + uv)
    pub slice_visible: bool,
    pub slice_opacity: f32,
    pub slice_dirty: bool,

    pub vel_sdf_grid: Vec<[f32; 4]>,
    pub grid_dims: [u32; 3],
    pub grid_domain: [f32; 3],
    pub vmax: f32,
    pub grid_dirty: bool,

    pub particles_enabled: bool,
    pub particle_count: u32,
    pub particle_speed: f32,
    pub streak_len: f32,

    pub extra_lines: Vec<LineVertex>,
    pub extra_lines_dirty: bool,
}

/// Persistent GPU resources stored inside `egui_wgpu::RenderState::renderer` CallbackResources.
pub struct ViewportGpuResources {
    mesh_pipeline: wgpu::RenderPipeline,
    wire_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    stream_pipeline: wgpu::RenderPipeline,
    slice_pipeline: wgpu::RenderPipeline,
    compute_pipeline: wgpu::ComputePipeline,

    cam_buf: wgpu::Buffer,
    cam_bg: wgpu::BindGroup,

    mesh_vbuf: wgpu::Buffer,
    mesh_ibuf: wgpu::Buffer,
    mesh_icount: u32,

    grid_lines_vbuf: wgpu::Buffer,
    grid_lines_count: u32,

    extra_lines_vbuf: wgpu::Buffer,
    extra_lines_count: u32,

    slice_vbuf: wgpu::Buffer,
    slice_ibuf: wgpu::Buffer,
    slice_tex: wgpu::Texture,
    slice_bg: wgpu::BindGroup,
    slice_bgl: wgpu::BindGroupLayout,
    slice_sampler: wgpu::Sampler,
    slice_tex_size: (u32, u32),

    // GPU Compute particle system buffers
    sim_buf: wgpu::Buffer,
    vel_sdf_buf: wgpu::Buffer,
    vel_sdf_cap: usize,
    particles_buf: wgpu::Buffer,
    stream_vbuf: wgpu::Buffer,
    compute_bgl: wgpu::BindGroupLayout,
    compute_bg: wgpu::BindGroup,

    // Depth buffer recreated when viewport size changes
    depth_view: Option<wgpu::TextureView>,
    depth_size: (u32, u32),
}

impl ViewportGpuResources {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("PhysForge WGSL Shaders"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders.wgsl").into()),
        });

        // Camera uniform bind group (group 0)
        let cam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cam_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let cam_init = CameraUniform {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            eye_pos: [0.0, 1.0, 2.5, 1.0],
            light_dir: [2.5, 4.0, 2.5, 0.0],
            flags: [0.0, 0.6, 0.0, 0.0],
        };
        let cam_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cam_buf"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&cam_buf, 0, bytemuck::bytes_of(&cam_init));

        let cam_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cam_bg"),
            layout: &cam_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: cam_buf.as_entire_binding(),
            }],
        });

        // Slice texture bind group layout (group 1)
        let slice_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("slice_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let slice_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("slice_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let (slice_tex, slice_bg) = Self::create_slice_texture(device, &slice_bgl, &slice_sampler, 64, 32);

        let depth_state = Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });
        let depth_read_only = Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });

        // 1. Solid 3D Mesh Pipeline
        let mesh_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh_pl_layout"),
            bind_group_layouts: &[&cam_bgl],
            push_constant_ranges: &[],
        });
        let mesh_vbl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<MeshVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 24, shader_location: 2 },
            ],
        };
        let mesh_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mesh_pipeline"),
            layout: Some(&mesh_pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_mesh"),
                buffers: &[mesh_vbl.clone()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_mesh"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: depth_state.clone(),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // Wireframe line-list fallback pipeline using polygon_mode if available or line topology
        let wire_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("wire_pipeline"),
            layout: Some(&mesh_pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_mesh"),
                buffers: &[mesh_vbl],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_mesh"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: depth_state.clone(),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // 2. Domain Lines & Axes Pipeline
        let line_vbl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<LineVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 16, shader_location: 1 },
            ],
        };
        let line_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("line_pipeline"),
            layout: Some(&mesh_pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_line"),
                buffers: &[line_vbl.clone()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_line"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: depth_read_only.clone(),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // Crisp alpha-blended streamlines pipeline (vivid and readable on light SolidWorks viewport!)
        let stream_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("stream_pipeline"),
            layout: Some(&mesh_pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_line"),
                buffers: &[line_vbl],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_line"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: depth_read_only.clone(),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // 3. Volumetric Cut-Plane Slice Pipeline
        let slice_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("slice_pl_layout"),
            bind_group_layouts: &[&cam_bgl, &slice_bgl],
            push_constant_ranges: &[],
        });
        let slice_vbl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<SliceVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 12, shader_location: 1 },
            ],
        };
        let slice_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("slice_pipeline"),
            layout: Some(&slice_pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_slice"),
                buffers: &[slice_vbl],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_slice"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: depth_read_only,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // 4. WGSL GPU Compute Pipeline for 200,000+ RK2 Particles
        let compute_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("compute_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let compute_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("compute_pl_layout"),
            bind_group_layouts: &[&compute_bgl],
            push_constant_ranges: &[],
        });
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_particles"),
            layout: Some(&compute_pl_layout),
            module: &shader,
            entry_point: Some("cs_particles"),
            compilation_options: Default::default(),
            cache: None,
        });

        // Initial buffers
        let mesh_vbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mesh_vbuf"),
            size: 64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mesh_ibuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mesh_ibuf"),
            size: 64,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let grid_verts = build_domain_grid_lines();
        let grid_lines_vbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grid_lines_vbuf"),
            size: (grid_verts.len() * std::mem::size_of::<LineVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&grid_lines_vbuf, 0, bytemuck::cast_slice(&grid_verts));

        let extra_lines_vbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("extra_lines_vbuf"),
            size: 64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let slice_vbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("slice_vbuf"),
            size: (4 * std::mem::size_of::<SliceVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let slice_indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
        let slice_ibuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("slice_ibuf"),
            size: (6 * 4) as u64,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&slice_ibuf, 0, bytemuck::cast_slice(&slice_indices));

        // Particle GPU buffers (200k max preallocated -> zero reallocation when user slides particle count!)
        let sim_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sim_buf"),
            size: std::mem::size_of::<SimParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let vel_sdf_cap = 64 * 32 * 32;
        let vel_sdf_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vel_sdf_buf"),
            size: (vel_sdf_cap * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut init_particles = Vec::with_capacity(MAX_GPU_PARTICLES as usize);
        let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
        let mut nf = || -> f32 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            ((rng >> 40) as f32) / ((1u32 << 24) as f32)
        };
        for _ in 0..MAX_GPU_PARTICLES {
            init_particles.push([0.04 + nf() * 1.90, 0.06 + nf() * 0.88, 0.06 + nf() * 0.88, nf() * 2.5]);
        }
        let particles_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particles_buf"),
            size: (MAX_GPU_PARTICLES as usize * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&particles_buf, 0, bytemuck::cast_slice(&init_particles));

        let stream_vbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stream_vbuf"),
            size: (MAX_GPU_PARTICLES as usize * 2 * std::mem::size_of::<LineVertex>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX,
            mapped_at_creation: false,
        });

        let compute_bg = Self::create_compute_bg(device, &compute_bgl, &sim_buf, &vel_sdf_buf, &particles_buf, &stream_vbuf);

        Self {
            mesh_pipeline,
            wire_pipeline,
            line_pipeline,
            stream_pipeline,
            slice_pipeline,
            compute_pipeline,
            cam_buf,
            cam_bg,
            mesh_vbuf,
            mesh_ibuf,
            mesh_icount: 0,
            grid_lines_vbuf,
            grid_lines_count: grid_verts.len() as u32,
            extra_lines_vbuf,
            extra_lines_count: 0,
            slice_vbuf,
            slice_ibuf,
            slice_tex,
            slice_bg,
            slice_bgl,
            slice_sampler,
            slice_tex_size: (64, 32),
            sim_buf,
            vel_sdf_buf,
            vel_sdf_cap,
            particles_buf,
            stream_vbuf,
            compute_bgl,
            compute_bg,
            depth_view: None,
            depth_size: (0, 0),
        }
    }

    fn create_slice_texture(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        w: u32,
        h: u32,
    ) -> (wgpu::Texture, wgpu::BindGroup) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("slice_tex"),
            size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("slice_bg"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        });
        (tex, bg)
    }

    fn create_compute_bg(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        sim_buf: &wgpu::Buffer,
        vel_sdf_buf: &wgpu::Buffer,
        particles_buf: &wgpu::Buffer,
        stream_vbuf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("compute_bg"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: sim_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: vel_sdf_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: particles_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: stream_vbuf.as_entire_binding() },
            ],
        })
    }
}

/// Per-frame paint callback registered with egui_wgpu.
pub struct ViewportCallback {
    pub shared: Arc<Mutex<ViewportShared>>,
    pub view_proj: Mat4,
    pub eye_pos: Vec3,
    pub dt: f32,
    pub time_sec: f32,
    pub vp_px: (u32, u32),
}

impl egui_wgpu::CallbackTrait for ViewportCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(gpu) = resources.get_mut::<ViewportGpuResources>() else {
            return Vec::new();
        };
        let mut sh = self.shared.lock().unwrap();

        // Update depth buffer if needed
        let (pw, ph) = (self.vp_px.0.max(1), self.vp_px.1.max(1));
        if gpu.depth_size != (pw, ph) || gpu.depth_view.is_none() {
            let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("vp_depth"),
                size: wgpu::Extent3d { width: pw, height: ph, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            gpu.depth_view = Some(depth_tex.create_view(&wgpu::TextureViewDescriptor::default()));
            gpu.depth_size = (pw, ph);
        }

        // Camera uniform
        let cam_u = CameraUniform {
            view_proj: self.view_proj.to_cols_array_2d(),
            eye_pos: [self.eye_pos.x, self.eye_pos.y, self.eye_pos.z, 1.0],
            light_dir: [2.5, 4.0, 2.5, 0.0],
            flags: [0.0, sh.slice_opacity, self.time_sec, 0.0],
        };
        queue.write_buffer(&gpu.cam_buf, 0, bytemuck::bytes_of(&cam_u));

        // Upload 3D mesh vertices/indices when dirty
        if sh.mesh_dirty && !sh.mesh_verts.is_empty() && !sh.mesh_indices.is_empty() {
            let vbytes = bytemuck::cast_slice(&sh.mesh_verts);
            let ibytes = bytemuck::cast_slice(&sh.mesh_indices);
            if gpu.mesh_vbuf.size() < vbytes.len() as u64 {
                gpu.mesh_vbuf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("mesh_vbuf"),
                    size: vbytes.len() as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }
            if gpu.mesh_ibuf.size() < ibytes.len() as u64 {
                gpu.mesh_ibuf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("mesh_ibuf"),
                    size: ibytes.len() as u64,
                    usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }
            queue.write_buffer(&gpu.mesh_vbuf, 0, vbytes);
            queue.write_buffer(&gpu.mesh_ibuf, 0, ibytes);
            gpu.mesh_icount = sh.mesh_indices.len() as u32;
            sh.mesh_dirty = false;
        }

        // Upload extra force/clamp lines
        if sh.extra_lines_dirty {
            if !sh.extra_lines.is_empty() {
                let bytes = bytemuck::cast_slice(&sh.extra_lines);
                if gpu.extra_lines_vbuf.size() < bytes.len() as u64 {
                    gpu.extra_lines_vbuf = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("extra_lines_vbuf"),
                        size: bytes.len() as u64,
                        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                }
                queue.write_buffer(&gpu.extra_lines_vbuf, 0, bytes);
                gpu.extra_lines_count = sh.extra_lines.len() as u32;
            } else {
                gpu.extra_lines_count = 0;
            }
            sh.extra_lines_dirty = false;
        }

        // Upload cut-plane texture & quad when dirty
        if sh.slice_dirty && sh.slice_w > 0 && sh.slice_h > 0 && sh.slice_rgba.len() == (sh.slice_w * sh.slice_h * 4) as usize {
            if gpu.slice_tex_size != (sh.slice_w, sh.slice_h) {
                let (tex, bg) = ViewportGpuResources::create_slice_texture(
                    device, &gpu.slice_bgl, &gpu.slice_sampler, sh.slice_w, sh.slice_h,
                );
                gpu.slice_tex = tex;
                gpu.slice_bg = bg;
                gpu.slice_tex_size = (sh.slice_w, sh.slice_h);
            }
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &gpu.slice_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &sh.slice_rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(sh.slice_w * 4),
                    rows_per_image: Some(sh.slice_h),
                },
                wgpu::Extent3d { width: sh.slice_w, height: sh.slice_h, depth_or_array_layers: 1 },
            );
            let q = sh.slice_quad;
            let verts = [
                SliceVertex { pos: [q[0], q[1], q[2]], uv: [q[3], q[4]] },
                SliceVertex { pos: [q[5], q[6], q[7]], uv: [q[8], q[9]] },
                SliceVertex { pos: [q[10], q[11], q[12]], uv: [q[13], q[14]] },
                SliceVertex { pos: [q[15], q[16], q[17]], uv: [q[18], q[19]] },
            ];
            queue.write_buffer(&gpu.slice_vbuf, 0, bytemuck::cast_slice(&verts));
            sh.slice_dirty = false;
        }

        // Upload 3D velocity+SDF storage buffer for WGSL compute shader
        if sh.grid_dirty && !sh.vel_sdf_grid.is_empty() {
            if sh.vel_sdf_grid.len() > gpu.vel_sdf_cap {
                gpu.vel_sdf_cap = sh.vel_sdf_grid.len();
                gpu.vel_sdf_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("vel_sdf_buf"),
                    size: (gpu.vel_sdf_cap * 16) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                gpu.compute_bg = ViewportGpuResources::create_compute_bg(
                    device, &gpu.compute_bgl, &gpu.sim_buf, &gpu.vel_sdf_buf, &gpu.particles_buf, &gpu.stream_vbuf,
                );
            }
            queue.write_buffer(&gpu.vel_sdf_buf, 0, bytemuck::cast_slice(&sh.vel_sdf_grid));
            sh.grid_dirty = false;
        }

        // Dispatch WGSL GPU Compute Shader for up to 200,000 RK2 streamlines!
        let pcount = sh.particle_count.clamp(1000, MAX_GPU_PARTICLES);
        let opacity = (0.85 * (12000.0f32 / (pcount as f32).max(4000.0)).powf(0.36)).clamp(0.16, 0.85);
        let sim_u = SimParams {
            dims: [sh.grid_dims[0], sh.grid_dims[1], sh.grid_dims[2], pcount],
            domain: [sh.grid_domain[0].max(0.1), sh.grid_domain[1].max(0.1), sh.grid_domain[2].max(0.1), sh.vmax.max(0.5)],
            step: [self.dt, self.time_sec, sh.particle_speed, sh.streak_len],
            extra: [opacity, if sh.particles_enabled && sh.grid_dims[0] > 1 { 1.0 } else { 0.0 }, 0.0, 0.0],
        };
        queue.write_buffer(&gpu.sim_buf, 0, bytemuck::bytes_of(&sim_u));

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("PhysForge Particle Advection"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&gpu.compute_pipeline);
            cpass.set_bind_group(0, &gpu.compute_bg, &[]);
            let groups = (pcount + 127) / 128;
            cpass.dispatch_workgroups(groups, 1, 1);
        }

        Vec::new()
    }

    fn paint(
        &self,
        info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        let Some(gpu) = resources.get::<ViewportGpuResources>() else {
            return;
        };
        let sh = self.shared.lock().unwrap();
        let _ = info;

        // 1. Domain wireframe, floor grid & coordinate triad
        render_pass.set_pipeline(&gpu.line_pipeline);
        render_pass.set_bind_group(0, &gpu.cam_bg, &[]);
        render_pass.set_vertex_buffer(0, gpu.grid_lines_vbuf.slice(..));
        render_pass.draw(0..gpu.grid_lines_count, 0..1);

        if gpu.extra_lines_count > 0 {
            render_pass.set_vertex_buffer(0, gpu.extra_lines_vbuf.slice(..));
            render_pass.draw(0..gpu.extra_lines_count, 0..1);
        }

        // 2. 3D CAD Mesh (lit + scalar colormap + live structural deformation)
        if gpu.mesh_icount > 0 {
            render_pass.set_pipeline(if sh.show_wireframe { &gpu.wire_pipeline } else { &gpu.mesh_pipeline });
            render_pass.set_bind_group(0, &gpu.cam_bg, &[]);
            render_pass.set_vertex_buffer(0, gpu.mesh_vbuf.slice(..));
            render_pass.set_index_buffer(gpu.mesh_ibuf.slice(..), wgpu::IndexFormat::Uint32);
            render_pass.draw_indexed(0..gpu.mesh_icount, 0, 0..1);
        }

        // 3. Movable 3D Volumetric Cut-Plane Slice
        if sh.slice_visible && sh.slice_w > 0 && sh.slice_h > 0 {
            render_pass.set_pipeline(&gpu.slice_pipeline);
            render_pass.set_bind_group(0, &gpu.cam_bg, &[]);
            render_pass.set_bind_group(1, &gpu.slice_bg, &[]);
            render_pass.set_vertex_buffer(0, gpu.slice_vbuf.slice(..));
            render_pass.set_index_buffer(gpu.slice_ibuf.slice(..), wgpu::IndexFormat::Uint32);
            render_pass.draw_indexed(0..6, 0, 0..1);
        }

        // 4. GPU-computed 3D Flow Streamlines (up to 200,000!)
        if sh.particles_enabled && sh.grid_dims[0] > 1 {
            let pcount = sh.particle_count.clamp(1000, MAX_GPU_PARTICLES);
            render_pass.set_pipeline(&gpu.stream_pipeline);
            render_pass.set_bind_group(0, &gpu.cam_bg, &[]);
            render_pass.set_vertex_buffer(0, gpu.stream_vbuf.slice(..));
            render_pass.draw(0..(pcount * 2), 0..1);
        }
    }
}

fn push_line(out: &mut Vec<LineVertex>, a: [f32; 3], b: [f32; 3], color: [f32; 4]) {
    out.push(LineVertex { pos: a, _pad: 0.0, color });
    out.push(LineVertex { pos: b, _pad: 0.0, color });
}

fn build_domain_grid_lines() -> Vec<LineVertex> {
    let mut v = Vec::new();
    let box_col = [0.20, 0.32, 0.48, 0.55];
    let corners = [
        [-1.0, -0.5, -0.5], [1.0, -0.5, -0.5], [1.0, -0.5, 0.5], [-1.0, -0.5, 0.5],
        [-1.0,  0.5, -0.5], [1.0,  0.5, -0.5], [1.0,  0.5, 0.5], [-1.0,  0.5, 0.5],
    ];
    let edges = [
        (0,1),(1,2),(2,3),(3,0), (4,5),(5,6),(6,7),(7,4), (0,4),(1,5),(2,6),(3,7)
    ];
    for (a, b) in edges {
        push_line(&mut v, corners[a], corners[b], box_col);
    }

    // Floor engineering grid at Y = -0.501 (crisp CAD drafting gray on light studio backdrop)
    let gcol = [0.45, 0.52, 0.62, 0.35];
    for i in 0..=16 {
        let x = -1.0 + 2.0 * (i as f32 / 16.0);
        push_line(&mut v, [x, -0.501, -0.5], [x, -0.501, 0.5], gcol);
    }
    for j in 0..=8 {
        let z = -0.5 + 1.0 * (j as f32 / 8.0);
        push_line(&mut v, [-1.0, -0.501, z], [1.0, -0.501, z], gcol);
    }

    // Coordinate Triad at (-1.08, -0.5, -0.56)
    let o = [-1.08, -0.5, -0.56];
    push_line(&mut v, o, [o[0] + 0.22, o[1], o[2]], [0.85, 0.15, 0.15, 0.95]); // X (Flux)
    push_line(&mut v, o, [o[0], o[1] + 0.22, o[2]], [0.12, 0.68, 0.24, 0.95]); // Z_phys (Up)
    push_line(&mut v, o, [o[0], o[1], o[2] + 0.22], [0.12, 0.38, 0.85, 0.95]); // Y_phys (Width)

    // Inlet wind/water arrows on -X face
    let arr_c = [0.11, 0.38, 0.82, 0.80];
    for j in -1..=1 {
        for k in -1..=1 {
            let y = k as f32 * 0.26;
            let z = j as f32 * 0.26;
            push_line(&mut v, [-1.20, y, z], [-1.04, y, z], arr_c);
            push_line(&mut v, [-1.08, y + 0.025, z], [-1.04, y, z], arr_c);
            push_line(&mut v, [-1.08, y - 0.025, z], [-1.04, y, z], arr_c);
        }
    }
    v
}
