# PhysForge CAE Studio v1.0

Commercial-grade **AI-Accelerated Multiphysics CAE Desktop Workbench** built in **Native Rust (`eframe/egui` + `egui_dock` + `egui_plot` + `wgpu` DX12/Vulkan)** coupled with a **PyTorch GPU Multiphysics & Neural Operator Compute Engine (ROCm / CUDA)**.

## Architecture

- **`app/` — Native Rust Desktop Client (`physforge.exe`)**
  - Pro dockable engineering workspace (`egui_dock`, `egui_plot`)
  - Custom `wgpu` 3D Engineering Viewport (DirectX 12 / Vulkan / Metal)
  - WGSL GPU Compute Shader for up to **200,000 real-time RK2 streamlines** with exact SDF tangential sliding
  - Real-time 3D structural mesh flexion/deformation + surface scalar colormaps (Von Mises, Temperature, Pressure, Displacement, Custom PDE)
  - Native 3D CAD ingestion: `.glb` / `.gltf` (including `EXT_meshopt_compression` for all 2,595 NVIDIA SimReady assets), `.stl`, `.obj`
- **`engine/` — Modular GPU Multiphysics & AI Compute Engine**
  - **Fluid Dynamics (Wind & Water)** — Navier-Stokes 3D PI-TFNO + Staggered-MAC CFD reference
  - **Thermal 3D** — Conduction + Forced Convection PI-TFNO + FVM-SOR GPU reference
  - **Structural Mechanics 3D** — Linear Elasticity (Navier-Cauchy: rigidity, flexion, efforts, Von Mises stress, safety factor) PI-TFNO + Matrix-Free Voxel-FEM PCG GPU reference
  - **3-Way FSI + Thermal Coupling** — Fluid → Surface Pressure → Structural Flexion & Forced Thermal Cooling
  - **Equation Studio (`SymPy` → PyTorch GPU PDE Compiler)** — Type any symbolic 3D PDE, compile automatically, and train a custom 3D PI-TFNO via **Hybrid (Auto Numerical GPU Solver + PI-TFNO)** or **Pure Physics-Informed (PDE residual loss only)**!
  - **GPU Batching (`B = 1..32`)** and **Live Head-to-Head AI vs Traditional Solver Benchmark Duel**.

## Launch

```powershell
.\launch_physforge.ps1
```
