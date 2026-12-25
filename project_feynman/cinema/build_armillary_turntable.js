// PROJECT FEYNMAN — Brass & Crystal 3d_z^2 Quantum Armillary Turntable (Blender 5.3 via Baku)
import bpy from 'bpy';

const ROOT = './project_feynman';
const GLB = ROOT + '/cad/bloch_armillary.glb';
const BLEND = ROOT + '/cinema/armillary_turntable.blend';
const HERO_PNG = ROOT + '/cinema/feynman_armillary_cycles.png';

await ba.session.reset({ width: 1920, height: 1080, fps: 24 });
C.scene.frame_start = 1;
C.scene.frame_end = 288;

bpy.ops.import_scene.gltf({ filepath: GLB });

const imported = [];
let minZ = 1e9;
for (const ob of D.objects) {
  if (ob.type === 'MESH') {
    ob.scale = [10.0, 10.0, 10.0];
    ob.location = [ob.location[0] * 10.0, ob.location[1] * 10.0, ob.location[2] * 10.0];
    imported.push(ob);
  }
}
C.view_layer.update();
for (const ob of imported) {
  const m = ob.matrix_world;
  for (const c of ob.bound_box) {
    const wz = m[2][0] * c[0] + m[2][1] * c[1] + m[2][2] * c[2] + m[2][3];
    if (wz < minZ) minZ = wz;
  }
}
for (const ob of imported) {
  ob.location = [ob.location[0], ob.location[1], ob.location[2] - minZ];
}
C.view_layer.update();

function getBsdf(mat) {
  mat.use_nodes = true;
  for (const n of mat.node_tree.nodes) {
    if (n.type === 'BSDF_PRINCIPLED') return n;
  }
  return mat.node_tree.nodes.new('ShaderNodeBsdfPrincipled');
}

for (const mat of D.materials) {
  const n = mat.name.toLowerCase();
  const bsdf = getBsdf(mat);
  if (n.includes('sapphire')) {
    bsdf.inputs['Base Color'].default_value = [0.16, 0.56, 1.0, 1.0];
    bsdf.inputs['Metallic'].default_value = 0.05;
    bsdf.inputs['Roughness'].default_value = 0.06;
    if (bsdf.inputs['Transmission Weight']) bsdf.inputs['Transmission Weight'].default_value = 0.78;
    if (bsdf.inputs['IOR']) bsdf.inputs['IOR'].default_value = 1.52;
    if (bsdf.inputs['Coat Weight']) bsdf.inputs['Coat Weight'].default_value = 0.9;
    if (bsdf.inputs['Emission Color']) bsdf.inputs['Emission Color'].default_value = [0.04, 0.34, 1.0, 1.0];
    if (bsdf.inputs['Emission Strength']) bsdf.inputs['Emission Strength'].default_value = 0.85;
    mat.use_raytrace_refraction = true;
  } else if (n.includes('amber')) {
    bsdf.inputs['Base Color'].default_value = [1.0, 0.52, 0.14, 1.0];
    bsdf.inputs['Metallic'].default_value = 0.06;
    bsdf.inputs['Roughness'].default_value = 0.07;
    if (bsdf.inputs['Transmission Weight']) bsdf.inputs['Transmission Weight'].default_value = 0.74;
    if (bsdf.inputs['IOR']) bsdf.inputs['IOR'].default_value = 1.52;
    if (bsdf.inputs['Coat Weight']) bsdf.inputs['Coat Weight'].default_value = 0.9;
    if (bsdf.inputs['Emission Color']) bsdf.inputs['Emission Color'].default_value = [1.0, 0.28, 0.02, 1.0];
    if (bsdf.inputs['Emission Strength']) bsdf.inputs['Emission Strength'].default_value = 0.90;
    mat.use_raytrace_refraction = true;
  } else if (n.includes('nucleus')) {
    bsdf.inputs['Base Color'].default_value = [1.0, 0.82, 0.36, 1.0];
    bsdf.inputs['Metallic'].default_value = 0.96;
    bsdf.inputs['Roughness'].default_value = 0.12;
    if (bsdf.inputs['Emission Color']) bsdf.inputs['Emission Color'].default_value = [1.0, 0.74, 0.24, 1.0];
    if (bsdf.inputs['Emission Strength']) bsdf.inputs['Emission Strength'].default_value = 6.5;
  } else if (n.includes('brass')) {
    bsdf.inputs['Base Color'].default_value = [0.88, 0.68, 0.30, 1.0];
    bsdf.inputs['Metallic'].default_value = 0.96;
    bsdf.inputs['Roughness'].default_value = 0.19;
  } else if (n.includes('slate')) {
    bsdf.inputs['Base Color'].default_value = [0.055, 0.070, 0.100, 1.0];
    bsdf.inputs['Metallic'].default_value = 0.84;
    bsdf.inputs['Roughness'].default_value = 0.30;
  } else if (n.includes('rubber')) {
    bsdf.inputs['Base Color'].default_value = [0.025, 0.025, 0.030, 1.0];
    bsdf.inputs['Metallic'].default_value = 0.0;
    bsdf.inputs['Roughness'].default_value = 0.88;
  }
}

// Reflective dark obsidian museum stage
bpy.ops.mesh.primitive_cylinder_add({ vertices: 96, radius: 7.5, depth: 0.2, location: [0, 0, -0.1] });
const stage = C.active_object;
stage.name = 'MuseumStage';
const stageMat = D.materials.new('StageObsidian');
const sBsdf = getBsdf(stageMat);
sBsdf.inputs['Base Color'].default_value = [0.020, 0.026, 0.042, 1.0];
sBsdf.inputs['Metallic'].default_value = 0.35;
sBsdf.inputs['Roughness'].default_value = 0.15;
stage.data.materials.append(stageMat);

if (!C.scene.world) C.scene.world = D.worlds.new('FeynmanWorld');
const world = C.scene.world;
world.use_nodes = true;
let bgNode = null;
for (const n of world.node_tree.nodes) { if (n.type === 'BACKGROUND') bgNode = n; }
if (!bgNode) {
  bgNode = world.node_tree.nodes.new('ShaderNodeBackground');
  const outNode = world.node_tree.nodes.new('ShaderNodeOutputWorld');
  world.node_tree.links.new(bgNode.outputs['Background'], outNode.inputs['Surface']);
}
bgNode.inputs['Color'].default_value = [0.007, 0.011, 0.024, 1.0];
bgNode.inputs['Strength'].default_value = 1.0;

bpy.ops.object.empty_add({ type: 'PLAIN_AXES', location: [0, 0, 0.82] });
const tgt = C.active_object;
tgt.name = 'FocusTarget';

function addArea(name, loc, energy, size, color) {
  bpy.ops.object.light_add({ type: 'AREA', location: loc });
  const l = C.active_object;
  l.name = name;
  l.data.energy = energy;
  l.data.size = size;
  l.data.color = color;
  const c = l.constraints.new('TRACK_TO');
  c.target = tgt;
  c.track_axis = 'TRACK_NEGATIVE_Z';
  c.up_axis = 'UP_Y';
  return l;
}

addArea('KeyWarm', [-3.1, -3.2, 2.8], 165, 2.0, [1.0, 0.92, 0.80]);
addArea('RimCool', [3.2, 2.9, 2.9], 210, 2.3, [0.56, 0.80, 1.0]);
addArea('FillSoft', [3.4, -2.1, 1.3], 65, 2.6, [0.85, 0.89, 1.0]);
addArea('TopSpot', [0.0, 0.0, 3.8], 95, 1.0, [0.94, 0.97, 1.0]);

// Generous pulled-back framing: full plinth feet to top brass meridian ring
bpy.ops.object.camera_add({ location: [0, -4.65, 1.65] });
const cam = C.active_object;
cam.name = 'OrbitCamera';
cam.data.lens = 42;
const track = cam.constraints.new('TRACK_TO');
track.target = tgt;
track.track_axis = 'TRACK_NEGATIVE_Z';
track.up_axis = 'UP_Y';
C.scene.camera = cam;

const total = 288;
for (let f = 1; f <= total; f += 12) {
  const ang = ((f - 1) / total) * Math.PI * 2.0 - Math.PI * 0.5;
  const r = 4.55 + 0.25 * Math.sin(ang * 2.0);
  const z = 1.62 + 0.34 * Math.sin(ang + 0.35);
  cam.location = [r * Math.cos(ang), r * Math.sin(ang), z];
  cam.keyframe_insert('location', { frame: f });
}
cam.location = [4.55 * Math.cos(-Math.PI * 0.5), 4.55 * Math.sin(-Math.PI * 0.5), 1.62 + 0.34 * Math.sin(0.35)];
cam.keyframe_insert('location', { frame: 289 });

C.scene.eevee.use_raytracing = true;
C.scene.eevee.taa_render_samples = 24;

C.scene.frame_set(25);
C.scene.render.engine = 'CYCLES';
C.scene.cycles.device = 'GPU';
C.scene.cycles.samples = 96;
C.scene.cycles.use_denoising = true;

await ba.session.save({ path: BLEND });
const still = await ba.render.frame({ path: HERO_PNG, device: 'GPU', percentage: 100 });
return { minZ, hero_luma: still.stats.mean_luma, hero_path: HERO_PNG, blend: BLEND, warnings: still.warnings || [] };
