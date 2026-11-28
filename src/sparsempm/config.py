"""Typed scene and solver configuration schema backed by YAML."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

Vec3 = Tuple[float, float, float]


@dataclass
class DomainConfig:
    bounds_min: Vec3 = (0.0, 0.0, 0.0)
    bounds_max: Vec3 = (1.0, 0.6, 0.75)
    grid_res_x: int = 64
    gravity: Vec3 = (0.0, 0.0, -9.81)
    boundary_padding: int = 3
    boundary_friction: float = 0.05

    @property
    def dx(self) -> float:
        return (self.bounds_max[0] - self.bounds_min[0]) / float(self.grid_res_x)

    @property
    def grid_dims(self) -> Tuple[int, int, int]:
        dx = self.dx
        nx = self.grid_res_x
        ny = max(8, int(round((self.bounds_max[1] - self.bounds_min[1]) / dx)))
        nz = max(8, int(round((self.bounds_max[2] - self.bounds_min[2]) / dx)))
        return (nx, ny, nz)


@dataclass
class SolverConfig:
    kind: str = "dense"  # "dense" | "sparse"
    dt: float = 1.5e-4
    frame_dt: float = 1.0 / 30.0
    num_frames: int = 90
    cfl_max: float = 0.4
    fluid_eos_gamma: float = 7.0
    fluid_viscosity: float = 0.05
    damping: float = 0.0


@dataclass
class MaterialSpec:
    kind: str = "fluid"  # "fluid" | "jelly" | "snow" | "sand"
    density: float = 1000.0
    youngs_modulus: float = 5.0e4
    poissons_ratio: float = 0.35
    bulk_modulus: float = 1.2e5
    viscosity: float = 0.02
    theta_c: float = 2.5e-2
    theta_s: float = 7.5e-3
    hardening: float = 10.0
    friction_angle_deg: float = 30.0
    color: Vec3 = (0.15, 0.65, 0.90)


@dataclass
class ObjectSpec:
    name: str
    shape: str  # "box" | "sphere" | "mesh"
    material: MaterialSpec
    center: Vec3 = (0.5, 0.3, 0.3)
    size: Vec3 = (0.2, 0.2, 0.2)
    radius: float = 0.1
    scale: float = 0.25
    rotation_deg: Vec3 = (0.0, 0.0, 0.0)
    velocity: Vec3 = (0.0, 0.0, 0.0)
    mesh_path: Optional[str] = None
    particles_per_cell: int = 8
    embed_surface: bool = False
    spawn_frame: int = 0


@dataclass
class ReconstructConfig:
    particle_radius_factor: float = 0.55
    smoothing_length: float = 2.4
    cube_size: float = 0.65
    iso_threshold: float = 0.6
    mesh_smoothing_iters: int = 6
    normals_smoothing_iters: int = 4
    whitewater_speed_threshold: float = 1.65
    whitewater_height_bonus: float = 0.05


@dataclass
class RenderConfig:
    hdri: str = "assets/hdri/studio_small_09_2k.hdr"
    hdri_strength: float = 1.15
    hdri_rotation_deg: float = 35.0
    resolution_x: int = 1920
    resolution_y: int = 1080
    samples: int = 128
    fps: int = 30
    camera_location: Vec3 = (1.55, -1.05, 0.82)
    camera_look_at: Vec3 = (0.48, 0.30, 0.22)
    lens_mm: float = 55.0
    dof_fstop: float = 5.6
    tank_glass: bool = True
    water_absorption_color: Vec3 = (0.68, 0.93, 0.98)
    water_absorption_density: float = 3.2


@dataclass
class SceneConfig:
    name: str = "scene"
    output_dir: str = "outputs/default"
    domain: DomainConfig = field(default_factory=DomainConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    objects: List[ObjectSpec] = field(default_factory=list)
    reconstruct: ReconstructConfig = field(default_factory=ReconstructConfig)
    render: RenderConfig = field(default_factory=RenderConfig)


def _as_vec3(val: Any, default: Vec3) -> Vec3:
    if val is None:
        return default
    if len(val) != 3:
        raise ValueError(f"Expected 3-element vector, got {val}")
    return (float(val[0]), float(val[1]), float(val[2]))


def load_scene_config(path: str | Path) -> SceneConfig:
    cfg_path = Path(path).resolve()
    raw: Dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    dom_raw = raw.get("domain", {})
    domain = DomainConfig(
        bounds_min=_as_vec3(dom_raw.get("bounds_min"), (0.0, 0.0, 0.0)),
        bounds_max=_as_vec3(dom_raw.get("bounds_max"), (1.0, 0.6, 0.75)),
        grid_res_x=int(dom_raw.get("grid_res_x", 64)),
        gravity=_as_vec3(dom_raw.get("gravity"), (0.0, 0.0, -9.81)),
        boundary_padding=int(dom_raw.get("boundary_padding", 3)),
        boundary_friction=float(dom_raw.get("boundary_friction", 0.05)),
    )

    sol_raw = raw.get("solver", {})
    solver = SolverConfig(
        kind=str(sol_raw.get("kind", "dense")),
        dt=float(sol_raw.get("dt", 1.5e-4)),
        frame_dt=float(sol_raw.get("frame_dt", 1.0 / 30.0)),
        num_frames=int(sol_raw.get("num_frames", 90)),
        cfl_max=float(sol_raw.get("cfl_max", 0.4)),
        fluid_eos_gamma=float(sol_raw.get("fluid_eos_gamma", 7.0)),
        fluid_viscosity=float(sol_raw.get("fluid_viscosity", 0.05)),
        damping=float(sol_raw.get("damping", 0.0)),
    )

    objects: List[ObjectSpec] = []
    for obj_raw in raw.get("objects", []):
        mat_raw = obj_raw.get("material", {})
        mat = MaterialSpec(
            kind=str(mat_raw.get("kind", "fluid")),
            density=float(mat_raw.get("density", 1000.0)),
            youngs_modulus=float(mat_raw.get("youngs_modulus", 5.0e4)),
            poissons_ratio=float(mat_raw.get("poissons_ratio", 0.35)),
            bulk_modulus=float(mat_raw.get("bulk_modulus", 1.2e5)),
            viscosity=float(mat_raw.get("viscosity", 0.02)),
            theta_c=float(mat_raw.get("theta_c", 2.5e-2)),
            theta_s=float(mat_raw.get("theta_s", 7.5e-3)),
            hardening=float(mat_raw.get("hardening", 10.0)),
            friction_angle_deg=float(mat_raw.get("friction_angle_deg", 30.0)),
            color=_as_vec3(mat_raw.get("color"), (0.15, 0.65, 0.90)),
        )
        objects.append(
            ObjectSpec(
                name=str(obj_raw["name"]),
                shape=str(obj_raw["shape"]),
                material=mat,
                center=_as_vec3(obj_raw.get("center"), (0.5, 0.3, 0.3)),
                size=_as_vec3(obj_raw.get("size"), (0.2, 0.2, 0.2)),
                radius=float(obj_raw.get("radius", 0.1)),
                scale=float(obj_raw.get("scale", 0.25)),
                rotation_deg=_as_vec3(obj_raw.get("rotation_deg"), (0.0, 0.0, 0.0)),
                velocity=_as_vec3(obj_raw.get("velocity"), (0.0, 0.0, 0.0)),
                mesh_path=obj_raw.get("mesh_path"),
                particles_per_cell=int(obj_raw.get("particles_per_cell", 8)),
                embed_surface=bool(obj_raw.get("embed_surface", False)),
                spawn_frame=int(obj_raw.get("spawn_frame", 0)),
            )
        )

    rec_raw = raw.get("reconstruct", {})
    reconstruct = ReconstructConfig(
        particle_radius_factor=float(rec_raw.get("particle_radius_factor", 0.55)),
        smoothing_length=float(rec_raw.get("smoothing_length", 2.4)),
        cube_size=float(rec_raw.get("cube_size", 0.65)),
        iso_threshold=float(rec_raw.get("iso_threshold", 0.6)),
        mesh_smoothing_iters=int(rec_raw.get("mesh_smoothing_iters", 6)),
        normals_smoothing_iters=int(rec_raw.get("normals_smoothing_iters", 4)),
        whitewater_speed_threshold=float(rec_raw.get("whitewater_speed_threshold", 1.65)),
        whitewater_height_bonus=float(rec_raw.get("whitewater_height_bonus", 0.05)),
    )

    ren_raw = raw.get("render", {})
    render = RenderConfig(
        hdri=str(ren_raw.get("hdri", "assets/hdri/studio_small_09_2k.hdr")),
        hdri_strength=float(ren_raw.get("hdri_strength", 1.15)),
        hdri_rotation_deg=float(ren_raw.get("hdri_rotation_deg", 35.0)),
        resolution_x=int(ren_raw.get("resolution_x", 1920)),
        resolution_y=int(ren_raw.get("resolution_y", 1080)),
        samples=int(ren_raw.get("samples", 128)),
        fps=int(ren_raw.get("fps", 30)),
        camera_location=_as_vec3(ren_raw.get("camera_location"), (1.55, -1.05, 0.82)),
        camera_look_at=_as_vec3(ren_raw.get("camera_look_at"), (0.48, 0.30, 0.22)),
        lens_mm=float(ren_raw.get("lens_mm", 55.0)),
        dof_fstop=float(ren_raw.get("dof_fstop", 5.6)),
        tank_glass=bool(ren_raw.get("tank_glass", True)),
        water_absorption_color=_as_vec3(ren_raw.get("water_absorption_color"), (0.68, 0.93, 0.98)),
        water_absorption_density=float(ren_raw.get("water_absorption_density", 3.2)),
    )

    return SceneConfig(
        name=str(raw.get("name", cfg_path.stem)),
        output_dir=str(raw.get("output_dir", f"outputs/{cfg_path.stem}")),
        domain=domain,
        solver=solver,
        objects=objects,
        reconstruct=reconstruct,
        render=render,
    )
