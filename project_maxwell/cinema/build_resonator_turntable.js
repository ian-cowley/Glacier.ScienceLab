// PROJECT MAXWELL — Sapphire Photonic Crystal Cavity Turntable (Blender 5.3 via Baku)
import bpy from 'bpy';

const ROOT = './project_maxwell';
const GLB = ROOT + '/cad/photonic_resonator.glb';
const BLEND = ROOT + '/cinema/resonator_turntable.blend';
const HERO_PNG = ROOT + '/cinema/maxwell_resonator_cycles.png';

await ba.session.reset({ width: 1920, height: 1080, fps: 24 });
C.scene.frame_start = 1;
C.scene.frame_end = 288;

bpy.ops.import_scene.gltf({ filepath: GLB });
const imported = []; let minZ = 1e9;
for (const ob of D.objects) {
  if (ob.type === 'MESH') {
    ob.scale = [10, 10, 10];
    ob.location = [ob.location[0]*10, ob.location[1]*10, ob.location[2]*10];
    imported.push(ob);
  }
}
C.view_layer.update();
for (const ob of imported) {
  const m = ob.matrix_world;
  for (const c of ob.bound_box) {
    const wz = m[2][0]*c[0] + m[2][1]*c[1] + m[2][2]*c[2] + m[2][3];
    if (wz < minZ) minZ = wz;
  }
}
for (const ob of imported) ob.location = [ob.location[0], ob.location[1], ob.location[2] - minZ];
C.view_layer.update();

function getBsdf(mat) {
  mat.use_nodes = true;
  for (const n of mat.node_tree.nodes) { if (n.type === 'BSDF_PRINCIPLED') return n; }
  return mat.node_tree.nodes.new('ShaderNodeBsdfPrincipled');
}
for (const mat of D.materials) {
  const n = mat.name.toLowerCase(), b = getBsdf(mat);
  if (n.includes('sapphire')) {
    b.inputs['Base Color'].default_value = [0.08, 0.56, 1.0, 1.0];
    b.inputs['Roughness'].default_value = 0.05;
    if (b.inputs['Transmission Weight']) b.inputs['Transmission Weight'].default_value = 0.80;
    if (b.inputs['IOR']) b.inputs['IOR'].default_value = 1.77;
    if (b.inputs['Emission Color']) b.inputs['Emission Color'].default_value = [0.06, 0.42, 1.0, 1.0];
    if (b.inputs['Emission Strength']) b.inputs['Emission Strength'].default_value = 0.55;
    mat.use_raytrace_refraction = true;
  } else if (n.includes('ruby')) {
    b.inputs['Base Color'].default_value = [1.0, 0.28, 0.06, 1.0];
    b.inputs['Roughness'].default_value = 0.08;
    if (b.inputs['Emission Color']) b.inputs['Emission Color'].default_value = [1.0, 0.24, 0.04, 1.0];
    if (b.inputs['Emission Strength']) b.inputs['Emission Strength'].default_value = 6.5;
  } else if (n.includes('brass')) {
    b.inputs['Base Color'].default_value = [0.88, 0.68, 0.30, 1.0];
    b.inputs['Metallic'].default_value = 0.96; b.inputs['Roughness'].default_value = 0.19;
  } else if (n.includes('slate')) {
    b.inputs['Base Color'].default_value = [0.05, 0.065, 0.095, 1.0];
    b.inputs['Metallic'].default_value = 0.84; b.inputs['Roughness'].default_value = 0.29;
  } else if (n.includes('rubber')) {
    b.inputs['Base Color'].default_value = [0.025, 0.025, 0.030, 1.0]; b.inputs['Roughness'].default_value = 0.88;
  }
}

bpy.ops.mesh.primitive_cylinder_add({ vertices: 96, radius: 7.5, depth: 0.2, location: [0, 0, -0.1] });
const stage = C.active_object; stage.name = 'OpticalBench';
const sm = D.materials.new('BenchObsidian'); const sb = getBsdf(sm);
sb.inputs['Base Color'].default_value = [0.018, 0.024, 0.038, 1.0]; sb.inputs['Metallic'].default_value = 0.36; sb.inputs['Roughness'].default_value = 0.16;
stage.data.materials.append(sm);

if (!C.scene.world) C.scene.world = D.worlds.new('MaxwellWorld');
const w = C.scene.world; w.use_nodes = true;
let bgn = null; for (const n of w.node_tree.nodes) { if (n.type === 'BACKGROUND') bgn = n; }
if (!bgn) { bgn = w.node_tree.nodes.new('ShaderNodeBackground'); const on = w.node_tree.nodes.new('ShaderNodeOutputWorld'); w.node_tree.links.new(bgn.outputs['Background'], on.inputs['Surface']); }
bgn.inputs['Color'].default_value = [0.006, 0.010, 0.022, 1.0]; bgn.inputs['Strength'].default_value = 1.0;

bpy.ops.object.empty_add({ type: 'PLAIN_AXES', location: [0, 0, 0.36] });
const tgt = C.active_object; tgt.name = 'FocusTarget';

function addArea(nm, loc, e, sz, col) {
  bpy.ops.object.light_add({ type: 'AREA', location: loc });
  const l = C.active_object; l.name = nm; l.data.energy = e; l.data.size = sz; l.data.color = col;
  const c = l.constraints.new('TRACK_TO'); c.target = tgt; c.track_axis = 'TRACK_NEGATIVE_Z'; c.up_axis = 'UP_Y';
}
addArea('KeyWarm', [-2.8, -3.0, 2.5], 150, 1.8, [1.0, 0.90, 0.78]);
addArea('RimCool', [3.0, 2.8, 2.7], 210, 2.2, [0.56, 0.80, 1.0]);
addArea('FillSoft', [3.1, -2.0, 1.3], 60, 2.4, [0.86, 0.90, 1.0]);
addArea('TopSpot', [0.0, 0.0, 3.2], 85, 0.9, [1.0, 0.94, 0.88]);

bpy.ops.object.camera_add({ location: [0, -3.85, 1.65] });
const cam = C.active_object; cam.name = 'OrbitCamera'; cam.data.lens = 42;
const tr = cam.constraints.new('TRACK_TO'); tr.target = tgt; tr.track_axis = 'TRACK_NEGATIVE_Z'; tr.up_axis = 'UP_Y';
C.scene.camera = cam;

for (let f = 1; f <= 288; f += 12) {
  const a = ((f - 1) / 288) * Math.PI * 2 - Math.PI * 0.5;
  const r = 3.85 + 0.25 * Math.sin(a * 2);
  cam.location = [r * Math.cos(a), r * Math.sin(a), 1.62 + 0.34 * Math.sin(a + 0.4)];
  cam.keyframe_insert('location', { frame: f });
}
cam.location = [3.85 * Math.cos(-Math.PI * 0.5), 3.85 * Math.sin(-Math.PI * 0.5), 1.62 + 0.34 * Math.sin(0.4)];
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
return { minZ, hero_luma: still.stats.mean_luma, warnings: still.warnings || [] };
