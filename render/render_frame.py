#!/usr/bin/env python3
"""Cinema-grade headless Blender 4.2 LTS Cycles renderer for SparseMPM caches.

Features:
- Auto-configures Cycles GPU backend (METAL on Apple Silicon, CUDA on A100, OPTIX on RTX)
- AgX filmic color management + OpenImageDenoise + subtle Fog Glow bloom compositor
- Staged architectural studio environment (seamless cyclorama + matte plinth + thin optical glass tank)
- Physically based shaders:
    * Water: refractive Principled BSDF (IOR 1.333) + Volume Absorption (depth-dependent aqua)
    * Whitewater: Geometry-Nodes instanced spray/foam droplets
    * Jelly: glossy Random Walk Subsurface Scattering + slight transmission + smooth subdivision
    * Snow / Sand: sparkling snow SSS & granular quartz sand shaders
- Supports single frame (--frame N), frame range (--start S --end E), or raw particle debug view (--mode particles)

Usage:
    blender --background --python render/render_frame.py -- \
        --sim-dir outputs/midterm_preview_fast --frame 24 --samples 64 --device METAL
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import bpy
import numpy as np
from mathutils import Vector


def parse_args() -> argparse.Namespace:
    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="SparseMPM Headless Blender 4.2 Cycles Renderer")
    parser.add_argument("--sim-dir", type=Path, required=True, help="Simulation output dir with manifest.json")
    parser.add_argument("--frame", type=int, default=None, help="Render a single frame index")
    parser.add_argument("--start", type=int, default=0, help="Start frame (inclusive)")
    parser.add_argument("--end", type=int, default=None, help="End frame (exclusive)")
    parser.add_argument("--samples", type=int, default=None, help="Override Cycles sample count")
    parser.add_argument("--res-scale", type=float, default=1.0, help="Resolution multiplier (e.g. 0.5 for quick test)")
    parser.add_argument("--device", choices=["AUTO", "CUDA", "OPTIX", "METAL", "CPU"], default="AUTO")
    parser.add_argument("--mode", choices=["shaded", "particles"], default="shaded")
    parser.add_argument("--whitewater", action="store_true", help="Overlay splash whitewater droplets")
    parser.add_argument("--out-subdir", type=str, default=None, help="Output folder under sim-dir (default: renders or renders_particles)")
    parser.add_argument("--skip-existing", action="store_true", help="Skip frames whose output PNG already exists")
    parser.add_argument("--save-blend", action="store_true", help="Save a debug .blend file for inspection")
    return parser.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def configure_cycles(scene: bpy.types.Scene, device_pref: str, samples: int, res_x: int, res_y: int) -> str:
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"

    c = scene.cycles
    c.samples = samples
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.015
    c.use_denoising = True
    c.denoiser = "OPENIMAGEDENOISE"
    c.denoising_input_passes = "RGB_ALBEDO_NORMAL"

    # Generous bounces for crystal-clear optical glass + water refraction;
    # disable refractive caustics + enable Filter Glossy to prevent firefly flicker in animations
    c.max_bounces = 12
    c.diffuse_bounces = 4
    c.glossy_bounces = 8
    c.transmission_bounces = 12
    c.volume_bounces = 2
    c.transparent_max_bounces = 12
    c.caustics_reflective = False
    c.caustics_refractive = False
    c.blur_glossy = 1.0
    c.sample_clamp_direct = 12.0
    c.sample_clamp_indirect = 6.0

    # Blender 4.2 AgX Filmic Color Management
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = 0.0

    # GPU Device activation
    chosen = "CPU"
    if device_pref == "CPU":
        c.device = "CPU"
        return chosen

    order = ["METAL", "CUDA", "OPTIX"] if device_pref == "AUTO" else [device_pref]
    try:
        cprefs = bpy.context.preferences.addons["cycles"].preferences
        for ctype in order:
            try:
                cprefs.compute_device_type = ctype
                cprefs.get_devices()
                enabled = False
                for dev in cprefs.devices:
                    if dev.type == ctype:
                        dev.use = True
                        enabled = True
                    else:
                        dev.use = False
                if enabled:
                    c.device = "GPU"
                    chosen = ctype
                    break
            except Exception:
                continue
    except Exception:
        pass

    if chosen == "CPU":
        c.device = "CPU"

    if hasattr(c, "denoising_use_gpu"):
        c.denoising_use_gpu = chosen != "CPU"
    if hasattr(scene.render, "use_persistent_data"):
        scene.render.use_persistent_data = True

    gpu_denoise = getattr(c, "denoising_use_gpu", False)
    print(f"[Blender] Cycles active backend: {chosen} | {res_x}x{res_y} @ {samples} spp | GPU denoise: {gpu_denoise}")
    return chosen


def setup_compositor(scene: bpy.types.Scene) -> None:
    scene.use_nodes = True
    tree = scene.node_tree
    nodes = tree.nodes
    links = tree.links
    nodes.clear()

    rl = nodes.new("CompositorNodeRLayers")
    glare = nodes.new("CompositorNodeGlare")
    glare.glare_type = "FOG_GLOW"
    glare.quality = "HIGH"
    glare.threshold = 1.65
    glare.mix = -0.86
    glare.size = 7

    comp = nodes.new("CompositorNodeComposite")
    links.new(rl.outputs["Image"], glare.inputs["Image"])
    links.new(glare.outputs["Image"], comp.inputs["Image"])


def setup_world_and_lights(manifest: Dict, project_root: Path) -> None:
    scene = bpy.context.scene
    ren = manifest["render"]
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputWorld")
    bg = nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = float(ren.get("hdri_strength", 1.2))

    hdri_path = Path(ren.get("hdri", "assets/hdri/studio_small_09_2k.hdr"))
    if not hdri_path.is_absolute():
        hdri_path = project_root / hdri_path

    if hdri_path.exists():
        tex_coord = nodes.new("ShaderNodeTexCoord")
        mapping = nodes.new("ShaderNodeMapping")
        mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(float(ren.get("hdri_rotation_deg", 35.0))))
        env = nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(hdri_path))
        links.new(tex_coord.outputs["Generated"], mapping.inputs["Vector"])
        links.new(mapping.outputs["Vector"], env.inputs["Vector"])
        links.new(env.outputs["Color"], bg.inputs["Color"])
    else:
        bg.inputs["Color"].default_value = (0.28, 0.31, 0.36, 1.0)

    links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Studio softbox key light + subtle cool rim light
    bmin = np.array(manifest["domain"]["bounds_min"], dtype=np.float64)
    bmax = np.array(manifest["domain"]["bounds_max"], dtype=np.float64)
    center = 0.5 * (bmin + bmax)

    def add_area_light(name: str, loc: Tuple[float, float, float], target: np.ndarray, energy: float, size: float, color: Tuple[float, float, float]):
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.energy = energy
        ldata.size = size
        ldata.color = color
        lobj = bpy.data.objects.new(name, ldata)
        bpy.context.scene.collection.objects.link(lobj)
        lobj.location = loc
        direction = Vector(target.tolist()) - Vector(loc)
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    add_area_light(
        "KeySoftbox",
        (center[0] - 1.25, center[1] - 1.35, center[2] + 1.85),
        center,
        energy=180.0,
        size=1.35,
        color=(1.0, 0.97, 0.93),
    )
    add_area_light(
        "RimLight",
        (center[0] + 1.45, center[1] + 1.35, center[2] + 1.15),
        center,
        energy=115.0,
        size=0.95,
        color=(0.82, 0.92, 1.0),
    )
    add_area_light(
        "TopSpecStrip",
        (center[0], center[1] + 0.15, center[2] + 1.75),
        center,
        energy=55.0,
        size=0.6,
        color=(1.0, 1.0, 1.0),
    )


def build_materials(manifest: Dict) -> Dict[str, bpy.types.Material]:
    ren = manifest["render"]
    mats: Dict[str, bpy.types.Material] = {}

    # 1. Architectural matte warm-slate tabletop cyclorama
    mat_floor = bpy.data.materials.new("MatStudioFloor")
    mat_floor.use_nodes = True
    nt = mat_floor.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 9.0
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.65
    ramp_col = nt.nodes.new("ShaderNodeValToRGB")
    ramp_col.color_ramp.elements[0].position = 0.30
    ramp_col.color_ramp.elements[0].color = (0.14, 0.15, 0.17, 1.0)
    ramp_col.color_ramp.elements[1].position = 0.72
    ramp_col.color_ramp.elements[1].color = (0.21, 0.22, 0.24, 1.0)
    ramp_rough = nt.nodes.new("ShaderNodeValToRGB")
    ramp_rough.color_ramp.elements[0].color = (0.34, 0.34, 0.34, 1.0)
    ramp_rough.color_ramp.elements[1].color = (0.50, 0.50, 0.50, 1.0)
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.035

    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp_col.inputs["Fac"])
    nt.links.new(noise.outputs["Fac"], ramp_rough.inputs["Fac"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(ramp_col.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(ramp_rough.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["floor"] = mat_floor

    # 2. Dark anodized aluminum plinth + bright warm-travertine inner pool base (illuminates refracted water!)
    mat_plinth = bpy.data.materials.new("MatPlinth")
    mat_plinth.use_nodes = True
    bsdf = mat_plinth.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.045, 0.048, 0.055, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.78
    bsdf.inputs["Roughness"].default_value = 0.26
    mats["plinth"] = mat_plinth

    mat_bed = bpy.data.materials.new("MatPoolBed")
    mat_bed.use_nodes = True
    nt = mat_bed.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    checker = nt.nodes.new("ShaderNodeTexChecker")
    checker.inputs["Scale"].default_value = 18.0
    checker.inputs["Color1"].default_value = (0.76, 0.80, 0.83, 1.0)
    checker.inputs["Color2"].default_value = (0.64, 0.70, 0.75, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.32
    nt.links.new(tc.outputs["Object"], checker.inputs["Vector"])
    nt.links.new(checker.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mats["pool_bed"] = mat_bed

    # 3. Thin-wall optical aquarium glass (transparent to shadow rays -> bright clean water!)
    mat_glass = bpy.data.materials.new("MatOpticalGlass")
    mat_glass.use_nodes = True
    nt = mat_glass.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    lp = nt.nodes.new("ShaderNodeLightPath")
    glass = nt.nodes.new("ShaderNodeBsdfGlass")
    glass.inputs["Color"].default_value = (0.95, 0.99, 0.995, 1.0)
    glass.inputs["Roughness"].default_value = 0.012
    glass.inputs["IOR"].default_value = 1.49
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (0.985, 0.995, 0.995, 1.0)
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix.inputs["Fac"])
    nt.links.new(glass.outputs["BSDF"], mix.inputs[1])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    mats["glass"] = mat_glass

    # 4. Crystal physical water (IOR 1.333 + Volume Absorption + clean aqua shadow transmission)
    mat_water = bpy.data.materials.new("MatPhysicalWater")
    mat_water.use_nodes = True
    nt = mat_water.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    lp_w = nt.nodes.new("ShaderNodeLightPath")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.97, 0.995, 1.0, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.01
    bsdf.inputs["IOR"].default_value = 1.333
    bsdf.inputs["Transmission Weight"].default_value = 1.0
    bsdf.inputs["Coat Weight"].default_value = 0.15
    bsdf.inputs["Coat Roughness"].default_value = 0.01

    transp_w = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp_w.inputs["Color"].default_value = (0.84, 0.96, 0.99, 1.0)
    mix_w = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp_w.outputs["Is Shadow Ray"], mix_w.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], mix_w.inputs[1])
    nt.links.new(transp_w.outputs["BSDF"], mix_w.inputs[2])

    vol = nt.nodes.new("ShaderNodeVolumeAbsorption")
    abs_col = ren.get("water_absorption_color", [0.48, 0.88, 0.96])
    vol.inputs["Color"].default_value = (abs_col[0], abs_col[1], abs_col[2], 1.0)
    vol.inputs["Density"].default_value = float(ren.get("water_absorption_density", 3.6))

    nt.links.new(mix_w.outputs["Shader"], out.inputs["Surface"])
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    mats["water"] = mat_water

    # 5. Sparkling whitewater splash/foam droplets
    mat_ww = bpy.data.materials.new("MatWhitewater")
    mat_ww.use_nodes = True
    bsdf = mat_ww.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.94, 0.985, 1.0, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.16
    bsdf.inputs["Transmission Weight"].default_value = 0.45
    bsdf.inputs["IOR"].default_value = 1.333
    bsdf.inputs["Coat Weight"].default_value = 0.5
    mats["whitewater"] = mat_ww

    return mats


def make_solid_material(name: str, kind: str, color: Tuple[float, float, float]) -> bpy.types.Material:
    mat = bpy.data.materials.new(f"Mat_{name}")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    r, g, b = float(color[0]), float(color[1]), float(color[2])

    if kind == "jelly":
        bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.045
        bsdf.inputs["IOR"].default_value = 1.44
        bsdf.inputs["Transmission Weight"].default_value = 0.42
        bsdf.inputs["Subsurface Weight"].default_value = 0.52
        bsdf.inputs["Subsurface Scale"].default_value = 0.032
        bsdf.inputs["Subsurface Radius"].default_value = (
            max(0.18, r),
            max(0.18, g * 0.75),
            max(0.18, b * 0.65),
        )
        bsdf.inputs["Coat Weight"].default_value = 1.0
        bsdf.inputs["Coat Roughness"].default_value = 0.015
    elif kind == "snow":
        bsdf.inputs["Base Color"].default_value = (0.92, 0.95, 0.99, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.42
        bsdf.inputs["Subsurface Weight"].default_value = 0.55
        bsdf.inputs["Subsurface Scale"].default_value = 0.03
        bsdf.inputs["Subsurface Radius"].default_value = (0.55, 0.72, 1.0)
    elif kind == "sand":
        bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.78
    else:
        bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.25

    return mat


def add_box_mesh(name: str, bmin: Tuple[float, float, float], bmax: Tuple[float, float, float], mat: bpy.types.Material, bevel: float = 0.0) -> bpy.types.Object:
    cx = 0.5 * (bmin[0] + bmax[0])
    cy = 0.5 * (bmin[1] + bmax[1])
    cz = 0.5 * (bmin[2] + bmax[2])
    sx = bmax[0] - bmin[0]
    sy = bmax[1] - bmin[1]
    sz = bmax[2] - bmin[2]

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, cz))
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (sx, sy, sz)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel > 0.0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 3
    obj.data.materials.append(mat)
    return obj


def build_studio_stage(manifest: Dict, mats: Dict[str, bpy.types.Material]) -> None:
    dom = manifest["domain"]
    dx = float(manifest["dx"])
    pad = int(dom["boundary_padding"])
    nx, ny, nz = manifest["grid_dims"]
    bmin = np.array(dom["bounds_min"], dtype=np.float64)

    # Exact inner walls of simulated fluid domain
    ix0 = float(bmin[0] + pad * dx)
    iy0 = float(bmin[1] + pad * dx)
    iz0 = float(bmin[2] + pad * dx)
    ix1 = float(bmin[0] + (nx - pad) * dx)
    iy1 = float(bmin[1] + (ny - pad) * dx)
    iz1 = float(bmin[2] + (nz - pad) * dx)

    # Nested-dielectric overlap: inset glass inner walls by 1.2mm relative to the
    # reconstructed fluid AABB so water cleanly enters the 8mm glass wall with ZERO
    # intervening air gap (eliminates grazing Total Internal Reflection milkiness).
    overlap = 0.0012
    wall_t = 0.008
    plinth_h = 0.022
    gx0, gy0, gz0 = ix0 + overlap, iy0 + overlap, iz0 + overlap
    gx1, gy1, gz1 = ix1 - overlap, iy1 - overlap, min(iz1, iz0 + 0.56)
    floor_z = gz0 - wall_t - plinth_h

    # Large seamless studio floor
    bpy.ops.mesh.primitive_plane_add(size=16.0, location=(0.5 * (ix0 + ix1), 0.5 * (iy0 + iy1), floor_z))
    floor = bpy.context.active_object
    floor.name = "StudioFloor"
    floor.data.materials.append(mats["floor"])

    # Sleek metallic display plinth + subtle bright architectural ceramic pool bed directly beneath glass
    add_box_mesh(
        "DisplayPlinth",
        (gx0 - wall_t - 0.008, gy0 - wall_t - 0.008, floor_z),
        (gx1 + wall_t + 0.008, gy1 + wall_t + 0.008, gz0 - wall_t),
        mats["plinth"],
        bevel=0.003,
    )
    add_box_mesh(
        "PoolCeramicBed",
        (gx0, gy0, gz0 - wall_t - 0.0005),
        (gx1, gy1, gz0 - wall_t + 0.001),
        mats["pool_bed"],
        bevel=0.0,
    )

    if manifest["render"].get("tank_glass", True):
        # Bottom glass slab + 4 thin side panes (open top)
        add_box_mesh("GlassBottom", (gx0 - wall_t, gy0 - wall_t, gz0 - wall_t), (gx1 + wall_t, gy1 + wall_t, gz0), mats["glass"], bevel=0.001)
        add_box_mesh("GlassLeft", (gx0 - wall_t, gy0 - wall_t, gz0), (gx0, gy1 + wall_t, gz1), mats["glass"], bevel=0.001)
        add_box_mesh("GlassRight", (gx1, gy0 - wall_t, gz0), (gx1 + wall_t, gy1 + wall_t, gz1), mats["glass"], bevel=0.001)
        add_box_mesh("GlassBack", (gx0, gy1, gz0), (gx1, gy1 + wall_t, gz1), mats["glass"], bevel=0.001)
        add_box_mesh("GlassFront", (gx0, gy0 - wall_t, gz0), (gx1, gy0, gz1), mats["glass"], bevel=0.001)


def setup_camera(manifest: Dict) -> bpy.types.Object:
    ren = manifest["render"]
    cam_data = bpy.data.cameras.new("MainCamera")
    cam_data.lens = float(ren.get("lens_mm", 55.0))
    cam_obj = bpy.data.objects.new("MainCamera", cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    loc = Vector(ren["camera_location"])
    look_at = Vector(ren["camera_look_at"])
    cam_obj.location = loc
    cam_obj.rotation_euler = (look_at - loc).to_track_quat("-Z", "Y").to_euler()

    fstop = float(ren.get("dof_fstop", 5.6))
    if fstop > 0.0:
        cam_data.dof.use_dof = True
        cam_data.dof.focus_distance = (look_at - loc).length
        cam_data.dof.aperture_fstop = fstop
    return cam_obj


def create_mesh_object(name: str, verts: np.ndarray, faces: np.ndarray, mat: bpy.types.Material, subdiv: int = 0) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    verts_f32 = np.ascontiguousarray(verts, dtype=np.float32)
    faces_i32 = np.ascontiguousarray(faces, dtype=np.int32)
    n_verts = int(verts_f32.shape[0])
    n_faces = int(faces_i32.shape[0])

    if n_faces > 0 and faces_i32.ndim == 2 and faces_i32.shape[1] == 3:
        # Fast C-level bulk upload (orders of magnitude faster than from_pydata on 1M-tri fluid meshes)
        mesh.vertices.add(n_verts)
        mesh.vertices.foreach_set("co", verts_f32.ravel())

        n_loops = n_faces * 3
        mesh.loops.add(n_loops)
        mesh.loops.foreach_set("vertex_index", faces_i32.ravel())

        mesh.polygons.add(n_faces)
        mesh.polygons.foreach_set("loop_start", np.arange(0, n_loops, 3, dtype=np.int32))
        mesh.polygons.foreach_set("loop_total", np.full(n_faces, 3, dtype=np.int32))
        mesh.polygons.foreach_set("use_smooth", np.ones(n_faces, dtype=np.bool_))
        mesh.update(calc_edges=True)
    else:
        mesh.from_pydata(verts_f32.tolist(), [], faces_i32.tolist())
        if len(mesh.polygons) > 0:
            mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), dtype=np.bool_))
        mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(mat)
    if subdiv > 0:
        mod = obj.modifiers.new("Subsurf", "SUBSURF")
        mod.levels = subdiv
        mod.render_levels = subdiv
    return obj


def create_instanced_spheres(name: str, points: np.ndarray, radius: float, mat: bpy.types.Material) -> Optional[bpy.types.Object]:
    if len(points) == 0:
        return None

    # Prototype smooth icosphere hidden from viewport/render directly
    proto_name = f"{name}_ProtoSphere"
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=radius, location=(0.0, 0.0, -50.0))
    proto = bpy.context.active_object
    proto.name = proto_name
    for poly in proto.data.polygons:
        poly.use_smooth = True
    proto.data.materials.append(mat)
    proto.hide_render = True
    proto.hide_viewport = True

    pts_f32 = np.ascontiguousarray(points, dtype=np.float32)
    mesh = bpy.data.meshes.new(f"{name}_Pts")
    mesh.vertices.add(int(pts_f32.shape[0]))
    mesh.vertices.foreach_set("co", pts_f32.ravel())
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)

    mod = obj.modifiers.new("SphereInstancer", "NODES")
    ng = bpy.data.node_groups.new(f"{name}_GN", "GeometryNodeTree")
    mod.node_group = ng
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    nodes = ng.nodes
    links = ng.links
    n_in = nodes.new("NodeGroupInput")
    n_out = nodes.new("NodeGroupOutput")
    n_m2p = nodes.new("GeometryNodeMeshToPoints")
    n_info = nodes.new("GeometryNodeObjectInfo")
    n_info.inputs["Object"].default_value = proto
    n_info.inputs["As Instance"].default_value = True
    n_inst = nodes.new("GeometryNodeInstanceOnPoints")

    links.new(n_in.outputs["Geometry"], n_m2p.inputs["Mesh"])
    links.new(n_m2p.outputs["Points"], n_inst.inputs["Points"])
    links.new(n_info.outputs["Geometry"], n_inst.inputs["Instance"])
    links.new(n_inst.outputs["Instances"], n_out.inputs["Geometry"])
    return obj


def clear_dynamic_objects(dynamic_names: List[str]) -> None:
    for name in dynamic_names:
        obj = bpy.data.objects.get(name)
        if obj is not None:
            data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if data and data.users == 0:
                bpy.data.meshes.remove(data)
        proto = bpy.data.objects.get(f"{name}_ProtoSphere")
        if proto is not None:
            data = proto.data
            bpy.data.objects.remove(proto, do_unlink=True)
            if data and data.users == 0:
                bpy.data.meshes.remove(data)
        ng = bpy.data.node_groups.get(f"{name}_GN")
        if ng is not None:
            bpy.data.node_groups.remove(ng, do_unlink=True)
    dynamic_names.clear()


def main() -> None:
    args = parse_args()
    sim_dir = args.sim_dir.resolve()
    project_root = Path(__file__).resolve().parents[1]
    manifest = json.loads((sim_dir / "manifest.json").read_text(encoding="utf-8"))

    ren = manifest["render"]
    res_x = int(round(int(ren["resolution_x"]) * args.res_scale))
    res_y = int(round(int(ren["resolution_y"]) * args.res_scale))
    samples = int(args.samples) if args.samples is not None else int(ren["samples"])
    dx = float(manifest["dx"])

    if args.frame is not None:
        frame_ids = [args.frame]
    else:
        end = args.end if args.end is not None else int(manifest["num_frames"])
        frame_ids = list(range(args.start, end))

    out_sub = args.out_subdir or ("renders_particles" if args.mode == "particles" else "renders")
    out_dir = sim_dir / out_sub
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.skip_existing:
        pending = [f for f in frame_ids if not ((out_dir / f"frame_{f:04d}.png").exists() and (out_dir / f"frame_{f:04d}.png").stat().st_size > 0)]
        skipped = len(frame_ids) - len(pending)
        if skipped > 0:
            print(f"[Blender] Skipping {skipped} already-rendered frame(s) in {out_dir}")
        frame_ids = pending
        if not frame_ids:
            print("[Blender] All requested frames already exist; exiting.")
            return

    clear_scene()
    configure_cycles(bpy.context.scene, args.device, samples, res_x, res_y)
    setup_compositor(bpy.context.scene)
    setup_world_and_lights(manifest, project_root)
    mats = build_materials(manifest)
    build_studio_stage(manifest, mats)
    setup_camera(manifest)

    # Pre-load static topologies and solid materials
    embedded_specs = []
    for em in manifest.get("embedded_meshes", []):
        faces = np.load(sim_dir / em["faces_npy"]).astype(np.int32)
        mat = make_solid_material(em["name"], em["material"], tuple(em["color"]))
        embedded_specs.append((em, faces, mat))

    obj_mats: Dict[int, bpy.types.Material] = {}
    for o in manifest.get("objects", []):
        obj_mats[int(o["obj_id"])] = make_solid_material(o["name"], o["material"], tuple(o["color"]))

    embedded_oids = {int(em["obj_id"]) for em, _, _ in embedded_specs}
    has_non_embedded_solids = any(
        o["material"] != "fluid" and int(o["obj_id"]) not in embedded_oids
        for o in manifest.get("objects", [])
    )

    dynamic_names: List[str] = []

    for fidx in frame_ids:
        out_img = out_dir / f"frame_{fidx:04d}.png"
        if args.skip_existing and out_img.exists() and out_img.stat().st_size > 0:
            print(f"[Blender] Skipping existing frame {fidx:04d}")
            continue

        t_load0 = time.perf_counter()
        clear_dynamic_objects(dynamic_names)
        frame_npz = np.load(sim_dir / "frames" / f"frame_{fidx:04d}.npz")

        if args.mode == "particles":
            # Raw particle visualization (for midterm "particles vs photorealistic" comparison!)
            pts = frame_npz["x"]
            oids = frame_npz["obj_id"]
            for o in manifest.get("objects", []):
                oid = int(o["obj_id"])
                mask = oids == oid
                if np.any(mask):
                    sub = pts[mask]
                    stride = max(1, len(sub) // 25000)
                    name = f"Pts_{o['name']}"
                    create_instanced_spheres(name, sub[::stride], radius=dx * 0.34, mat=obj_mats[oid])
                    dynamic_names.append(name)
        else:
            # 1. Reconstructed physical water mesh + whitewater spray droplets
            recon_path = sim_dir / "recon" / f"fluid_{fidx:04d}.npz"
            if recon_path.exists():
                recon = np.load(recon_path)
                f_verts = recon["verts"]
                f_faces = recon["faces"]
                if len(f_verts) > 0 and len(f_faces) > 0:
                    create_mesh_object("WaterSurface", f_verts, f_faces, mats["water"], subdiv=0)
                    dynamic_names.append("WaterSurface")

                if args.whitewater:
                    ww_pos = recon["whitewater_pos"]
                    if len(ww_pos) > 0:
                        stride = max(1, len(ww_pos) // 3500)
                        create_instanced_spheres("WhitewaterSpray", ww_pos[::stride], radius=dx * 0.12, mat=mats["whitewater"])
                        dynamic_names.append("WhitewaterSpray")

            # 2. High-resolution embedded surface meshes (only subdivide coarse meshes < 20k faces)
            for em, faces, mat in embedded_specs:
                key = f"mesh_{em['name']}_verts"
                if key in frame_npz:
                    verts = frame_npz[key]
                    subdiv_level = 1 if len(faces) < 20_000 else 0
                    create_mesh_object(em["name"], verts, faces, mat, subdiv=subdiv_level)
                    dynamic_names.append(em["name"])

            # 3. Any non-fluid, non-embedded solid objects rendered as fine spheres
            if has_non_embedded_solids:
                pts = frame_npz["x"]
                oids = frame_npz["obj_id"]
                for o in manifest.get("objects", []):
                    oid = int(o["obj_id"])
                    if o["material"] == "fluid" or oid in embedded_oids:
                        continue
                    mask = oids == oid
                    if np.any(mask):
                        name = f"Solid_{o['name']}"
                        create_instanced_spheres(name, pts[mask], radius=dx * 0.32, mat=obj_mats[oid])
                        dynamic_names.append(name)

        t_load1 = time.perf_counter()

        if args.save_blend and fidx == frame_ids[0]:
            blend_path = sim_dir / "debug_scene.blend"
            bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
            print(f"[Blender] Saved scene template -> {blend_path}")

        bpy.context.scene.render.filepath = str(out_img)
        bpy.ops.render.render(write_still=True)
        t_ren1 = time.perf_counter()
        print(
            f"[Blender] Rendered frame {fidx:04d} "
            f"(load={t_load1 - t_load0:.2f}s, render={t_ren1 - t_load1:.2f}s) -> {out_img}"
        )


if __name__ == "__main__":
    main()
