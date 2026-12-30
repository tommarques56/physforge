// ============================================================================
// PhysForge CAE — Native WGSL Shaders (DirectX 12 / Vulkan / Metal via wgpu)
// ============================================================================
// Contains:
//   1. 3D CAD Mesh PBR/Engineering Shader (with live scalar heatmap & lighting)
//   2. 3D Lines / Domain Wireframe / Axes / Vector Field Shader
//   3. 3D Volumetric Cut-Plane Slice Shader
//   4. WGSL GPU Compute Shader for 200,000+ RK2 Flow Streamlines with Exact SDF Sliding!
// ============================================================================

struct CameraUniform {
    view_proj: mat4x4<f32>,
    eye_pos: vec4<f32>,
    light_dir: vec4<f32>,
    flags: vec4<f32>, // x=wireframe_tint, y=opacity, z=time, w=unused
};

@group(0) @binding(0)
var<uniform> cam: CameraUniform;

// -------------------- 1. 3D MESH SHADER --------------------
struct MeshVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
};

struct MeshVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
};

@vertex
fn vs_mesh(in: MeshVertIn) -> MeshVertOut {
    var out: MeshVertOut;
    out.clip_pos = cam.view_proj * vec4<f32>(in.pos, 1.0);
    out.world_pos = in.pos;
    out.normal = in.normal;
    out.color = in.color;
    return out;
}

@fragment
fn fs_mesh(in: MeshVertOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    var n = normalize(in.normal);
    let v = normalize(cam.eye_pos.xyz - in.world_pos);
    // Guarantee consistent solid CAD RealView shading on both sides & mirrored sub-assemblies
    if (!is_front || dot(n, v) < 0.0) {
        n = -n;
    }
    let l1 = normalize(cam.light_dir.xyz);
    let l2 = normalize(vec3<f32>(-2.2, 1.4, -2.0));
    let l3 = normalize(vec3<f32>(0.4, -2.5, 1.0));
    let h = normalize(l1 + v);

    let diff1 = max(dot(n, l1), 0.0);
    let diff2 = max(dot(n, l2), 0.0) * 0.40;
    let diff3 = max(dot(n, l3), 0.0) * 0.18;
    let spec = pow(max(dot(n, h), 0.0), 48.0) * 0.28;
    let rim = pow(1.0 - max(dot(n, v), 0.0), 3.0) * 0.14;

    let lit = in.color * (0.30 + 0.65 * diff1 + diff2 + diff3) + vec3<f32>(spec) + vec3<f32>(0.25, 0.55, 0.85) * rim;
    return vec4<f32>(lit, 1.0);
}

// -------------------- 2. 3D LINES / STREAMLINES SHADER --------------------
struct LineVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct LineVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_line(in: LineVertIn) -> LineVertOut {
    var out: LineVertOut;
    out.clip_pos = cam.view_proj * vec4<f32>(in.pos, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_line(in: LineVertOut) -> @location(0) vec4<f32> {
    if (in.color.a < 0.01) {
        discard;
    }
    return in.color;
}

// -------------------- 3. 3D VOLUMETRIC CUT-PLANE SLICE SHADER --------------------
struct SliceVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
};

struct SliceVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@group(1) @binding(0)
var slice_tex: texture_2d<f32>;
@group(1) @binding(1)
var slice_sampler: sampler;

@vertex
fn vs_slice(in: SliceVertIn) -> SliceVertOut {
    var out: SliceVertOut;
    out.clip_pos = cam.view_proj * vec4<f32>(in.pos, 1.0);
    out.uv = in.uv;
    return out;
}

@fragment
fn fs_slice(in: SliceVertOut) -> @location(0) vec4<f32> {
    let c = textureSample(slice_tex, slice_sampler, in.uv);
    if (c.a < 0.02) {
        discard;
    }
    return vec4<f32>(c.rgb, c.a * cam.flags.y);
}

// -------------------- 4. WGSL GPU COMPUTE SHADER (200K+ PARTICLES) --------------------
struct SimParams {
    dims: vec4<u32>,       // x=nx, y=ny, z=nz, w=particle_count
    domain: vec4<f32>,     // x=lx, y=ly, z=lz, w=vmax
    step: vec4<f32>,       // x=dt, y=time, z=speed_mul, w=streak_len
    extra: vec4<f32>,      // x=opacity, y=enabled, z=0, w=0
};

struct ParticleState {
    pos_age: vec4<f32>,    // xyz = physical coords in [0,lx]x[0,ly]x[0,lz], w = age
};

struct StreamVert {
    pos: vec3<f32>,
    _pad: f32,
    color: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> sim: SimParams;
@group(0) @binding(1)
var<storage, read> vel_sdf_grid: array<vec4<f32>>; // (ux, uy, uz, sdf) flat (i*ny + j)*nz + k
@group(0) @binding(2)
var<storage, read_write> particles: array<ParticleState>;
@group(0) @binding(3)
var<storage, read_write> line_verts: array<StreamVert>;

fn hash13(p3_in: vec3<f32>) -> f32 {
    var p3 = fract(p3_in * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn turbo_color(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let r = clamp(0.135 + t * (4.615 + t * (-42.66 + t * (132.13 + t * (-152.94 + t * 59.28)))), 0.0, 1.0);
    let g = clamp(0.091 + t * (2.264 + t * (4.246 + t * (-22.97 + t * (24.08 - t * 7.55)))), 0.0, 1.0);
    let b = clamp(0.450 + t * (3.120 + t * (-13.15 + t * (17.25 + t * (-9.48 + t * 1.92)))), 0.0, 1.0);
    return vec3<f32>(r, g, b);
}

fn sample_grid(p: vec3<f32>) -> vec4<f32> {
    let nx = i32(sim.dims.x);
    let ny = i32(sim.dims.y);
    let nz = i32(sim.dims.z);
    if (nx < 2 || ny < 2 || nz < 2) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let fx = clamp((p.x / sim.domain.x) * f32(nx - 1), 0.0, f32(nx - 1) - 0.001);
    let fy = clamp((p.y / sim.domain.y) * f32(ny - 1), 0.0, f32(ny - 1) - 0.001);
    let fz = clamp((p.z / sim.domain.z) * f32(nz - 1), 0.0, f32(nz - 1) - 0.001);

    let ix = i32(floor(fx));
    let iy = i32(floor(fy));
    let iz = i32(floor(fz));
    let tx = fx - f32(ix);
    let ty = fy - f32(iy);
    let tz = fz - f32(iz);

    let nyz = ny * nz;
    let i000 = ix * nyz + iy * nz + iz;
    let c000 = vel_sdf_grid[i000];
    let c100 = vel_sdf_grid[i000 + nyz];
    let c010 = vel_sdf_grid[i000 + nz];
    let c110 = vel_sdf_grid[i000 + nyz + nz];
    let c001 = vel_sdf_grid[i000 + 1];
    let c101 = vel_sdf_grid[i000 + nyz + 1];
    let c011 = vel_sdf_grid[i000 + nz + 1];
    let c111 = vel_sdf_grid[i000 + nyz + nz + 1];

    let c00 = mix(c000, c100, tx);
    let c10 = mix(c010, c110, tx);
    let c01 = mix(c001, c101, tx);
    let c11 = mix(c011, c111, tx);
    let c0 = mix(c00, c10, ty);
    let c1 = mix(c01, c11, ty);
    return mix(c0, c1, tz);
}

fn sdf_normal(p: vec3<f32>) -> vec3<f32> {
    let e = 0.022;
    let gx = sample_grid(p + vec3<f32>(e, 0.0, 0.0)).w - sample_grid(p - vec3<f32>(e, 0.0, 0.0)).w;
    let gy = sample_grid(p + vec3<f32>(0.0, e, 0.0)).w - sample_grid(p - vec3<f32>(0.0, e, 0.0)).w;
    let gz = sample_grid(p + vec3<f32>(0.0, 0.0, e)).w - sample_grid(p - vec3<f32>(0.0, 0.0, e)).w;
    let g = vec3<f32>(gx, gy, gz);
    let l = length(g);
    return select(vec3<f32>(0.0, 0.0, 1.0), g / l, l > 1e-5);
}

@compute @workgroup_size(128)
fn cs_particles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= sim.dims.w) {
        return;
    }

    if (sim.extra.y < 0.5) {
        line_verts[idx * 2u].color = vec4<f32>(0.0);
        line_verts[idx * 2u + 1u].color = vec4<f32>(0.0);
        return;
    }

    var st = particles[idx].pos_age;
    var pos = st.xyz;
    var age = st.w + sim.step.x;
    let vmax = max(sim.domain.w, 0.5);
    let norm_scale = 1.0 / vmax; // normalize physical m/s to visually consistent advection speed
    let sub_dt = min(sim.step.x, 0.033) * 0.45 * sim.step.z * norm_scale;

    let f0 = sample_grid(pos);
    let spd0 = length(f0.xyz) * norm_scale;
    let max_life = 1.6 + 2.4 * hash13(vec3<f32>(f32(idx) * 0.013, 1.7, 9.1));

    if (f0.w < -0.015 || spd0 < 0.02 || pos.x > sim.domain.x - 0.03 || pos.x < 0.01 ||
        pos.y < 0.03 || pos.y > sim.domain.y - 0.03 || pos.z < 0.03 || pos.z > sim.domain.z - 0.03 || age > max_life) {
        let seed = f32(idx) * 0.0173 + sim.step.y * 1.17;
        let r1 = hash13(vec3<f32>(seed, 1.13, 4.71));
        let r2 = hash13(vec3<f32>(seed * 1.71, 3.91, 8.23));
        let r3 = hash13(vec3<f32>(seed * 2.37, 7.19, 2.57));
        pos = vec3<f32>(0.02 + r1 * 0.08, 0.06 + r2 * 0.88, 0.06 + r3 * 0.88);
        age = 0.0;
    } else {
        // 2 RK2 sub-steps with exact SDF tangential sliding & surface push-out
        let margin = 0.024;
        for (var s: i32 = 0; s < 2; s = s + 1) {
            let f1 = sample_grid(pos);
            var vel1 = f1.xyz;
            if (f1.w < margin * 1.8) {
                let n = sdf_normal(pos);
                let vn = dot(vel1, n);
                if (vn < 0.0) {
                    vel1 = vel1 - vn * n;
                }
            }
            let mid = pos + 0.5 * sub_dt * vel1;
            let f2 = sample_grid(mid);
            var vel = select(vel1, f2.xyz, f2.w > 0.0);
            if (f2.w < margin * 1.8) {
                let n2 = sdf_normal(mid);
                let vn2 = dot(vel, n2);
                if (vn2 < 0.0) {
                    vel = vel - vn2 * n2;
                }
            }
            pos = pos + sub_dt * vel;
            let d_after = sample_grid(pos).w;
            if (d_after < margin) {
                let n_out = sdf_normal(pos);
                pos = pos + n_out * (margin - d_after + 0.004);
            }
        }
    }

    particles[idx].pos_age = vec4<f32>(pos, age);

    // Emit glowing velocity-aligned streamline segment directly into GPU vertex buffer
    let f_now = sample_grid(pos);
    let vel_now = f_now.xyz;
    let spd_norm = length(vel_now) * norm_scale;
    let tail_phys = pos - vel_now * norm_scale * (0.048 * sim.step.w);
    let tail_sdf = sample_grid(tail_phys).w;
    let safe_tail = select(tail_phys, mix(pos, tail_phys, 0.25), tail_sdf < 0.01);

    // Physical [0..2, 0..1, 0..1] -> Scene 3D (X=x-1, Y=z-0.5 [UP], Z=y-0.5)
    let p_head = vec3<f32>(pos.x - 1.0, pos.z - 0.5, pos.y - 0.5);
    let p_tail = vec3<f32>(safe_tail.x - 1.0, safe_tail.z - 0.5, safe_tail.y - 0.5);

    let col = turbo_color(spd_norm);
    let vis = select(0.0, 1.0, f_now.w > 0.008 && pos.x > 0.025 && pos.x < sim.domain.x - 0.025);
    let alpha = sim.extra.x * vis;

    line_verts[idx * 2u].pos = p_head;
    line_verts[idx * 2u].color = vec4<f32>(col, alpha);
    line_verts[idx * 2u + 1u].pos = p_tail;
    line_verts[idx * 2u + 1u].color = vec4<f32>(col * 0.65, alpha * 0.14);
}
