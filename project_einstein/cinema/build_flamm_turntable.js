// PROJECT EINSTEIN — Flamm's Paraboloid 360° Turntable Scene (Blender 5.3 via Baku)
import bpy from 'bpy';

const ROOT = './project_einstein';
const GLB = ROOT + '/cad/flamm_sculpture.glb';
const BLEND = ROOT + '/cinema/flamm_turntable.blend';
const HERO_PNG = ROOT + '/cinema/einstein_flamm_cycles.png';

await ba.session.reset({ width: 1920, height: 1080, fps: 24 });
C.scene.frame_start = 1;
C.scene.frame_end = 288;

// Import Sculta watertight GLB
bpy.ops.import_scene.gltf({ filepath: GLB });

// Scale imported meshes 10x to museum-table display scale (~1.64 m diameter)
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
// Seat flush on z = 0
for (const ob of imported) {
  ob.location = [ob.location[0], ob.location[1], ob.location[2] - minZ];
}
C.view_layer.update();

// Helper to build clean Principled BSDF materials
function getBsdf(mat) {
  mat.use_nodes = true;
  const nt = mat.node_tree;
  for (const n of nt.nodes) {
    if (n.type === 'BSDF_PRINCIPLED') return n;
  }
  const n = nt.nodes.new('ShaderNodeBsdfPrincipled');
  return n;
}

// Upgrade imported Sculta materials for photorealistic Cycles + EEVEE parity
for (const mat of D.materials) {
  const n = mat.name.toLowerCase();
  const bsdf = getBsdf(mat);
  if (n.includes('vantablack')) {
    bsdf.inputs['Base Color'].default_value = [0.001, 0.001, 0.002, 1.0];
    bsdf.inputs['Metallic'].default_value = 0.0;
    bsdf.inputs['Roughness'].default_value = 1.0;
    if (bsdf.inputs['Specular IOR Level']) bsdf.inputs['Specular IOR Level'].default_value = 0.0;
  } else if (n.includes('obsidian')) {
    bsdf.inputs['Base Color'].default_value = [0.16, 0.22, 0.34, 1.0];
    bsdf.inputs['Metallic'].default_value = 0.08;
    bsdf.inputs['Roughness'].default_value = 0.07;
    if (bsdf.inputs['Transmission Weight']) bsdf.inputs['Transmission Weight'].default_value = 0.78;
    if (bsdf.inputs['IOR']) bsdf.inputs['IOR'].default_value = 1.52;
    if (bsdf.inputs['Coat Weight']) bsdf.inputs['Coat Weight'].default_value = 0.85;
    mat.use_raytrace_refraction = true;
  } else if (n.includes('photon')) {
    bsdf.inputs['Base Color'].default_value = [1.0, 0.56, 0.12, 1.0];
    bsdf.inputs['Metallic'].default_value = 0.85;
    bsdf.inputs['Roughness'].default_value = 0.16;
    if (bsdf.inputs['Emission Color']) bsdf.inputs['Emission Color'].default_value = [1.0, 0.44, 0.06, 1.0];
    if (bsdf.inputs['Emission Strength']) bsdf.inputs['Emission Strength'].default_value = 6.0;
  } else if (n.includes('isco')) {
    bsdf.inputs['Base Color'].default_value = [0.98, 0.42, 0.08, 1.0];
    bsdf.inputs['Metallic'].default_value = 0.90;
    bsdf.inputs['Roughness'].default_value = 0.18;
    if (bsdf.inputs['Emission Color']) bsdf.inputs['Emission Color'].default_value = [1.0, 0.32, 0.04, 1.0];
    if (bsdf.inputs['Emission Strength']) bsdf.inputs['Emission Strength'].default_value = 3.8;
  } else if (n.includes('brass')) {
    bsdf.inputs['Base Color'].default_value = [0.86, 0.66, 0.28, 1.0];
    bsdf.inputs['Metallic'].default_value = 0.96;
    bsdf.inputs['Roughness'].default_value = 0.20;
  } else if (n.includes('slate')) {
    bsdf.inputs['Base Color'].default_value = [0.06, 0.075, 0.105, 1.0];
    bsdf.inputs['Metallic'].default_value = 0.84;
    bsdf.inputs['Roughness'].default_value = 0.30;
  } else if (n.includes('rubber')) {
    bsdf.inputs['Base Color'].default_value = [0.025, 0.025, 0.030, 1.0];
    bsdf.inputs['Metallic'].default_value = 0.0;
    bsdf.inputs['Roughness'].default_value = 0.88;
  }
}

// Reflective dark obsidian museum pedestal stage
bpy.ops.mesh.primitive_cylinder_add({ vertices: 96, radius: 6.5, depth: 0.2, location: [0, 0, -0.1] });
const stage = C.active_object;
stage.name = 'MuseumStage';
const stageMat = D.materials.new('StageObsidian');
const sBsdf = getBsdf(stageMat);
sBsdf.inputs['Base Color'].default_value = [0.022, 0.028, 0.042, 1.0];
sBsdf.inputs['Metallic'].default_value = 0.35;
sBsdf.inputs['Roughness'].default_value = 0.16;
stage.data.materials.append(stageMat);

// Cosmic dark world background
if (!C.scene.world) {
  C.scene.world = D.worlds.new('EinsteinWorld');
}
const world = C.scene.world;
world.use_nodes = true;
let bgNode = null;
for (const n of world.node_tree.nodes) {
  if (n.type === 'BACKGROUND') bgNode = n;
}
if (!bgNode) {
  bgNode = world.node_tree.nodes.new('ShaderNodeBackground');
  const outNode = world.node_tree.nodes.new('ShaderNodeOutputWorld');
  world.node_tree.links.new(bgNode.outputs['Background'], outNode.inputs['Surface']);
}
bgNode.inputs['Color'].default_value = [0.008, 0.011, 0.022, 1.0];
bgNode.inputs['Strength'].default_value = 1.0;

// 3-point museum gallery lighting
function addArea(name, loc, target, energy, size, color) {
  bpy.ops.object.light_add({ type: 'AREA', location: loc });
  const l = C.active_object;
  l.name = name;
  l.data.energy = energy;
  l.data.size = size;
  l.data.color = color;
  const dx = target[0] - loc[0], dy = target[1] - loc[1], dz = target[2] - loc[2];
  const empty = D.objects.get('FocusTarget');
  if (empty) {
    const c = l.constraints.new('TRACK_TO');
    c.target = empty;
    c.track_axis = 'TRACK_NEGATIVE_Z';
    c.up_axis = 'UP_Y';
  }
  return l;
}

bpy.ops.object.empty_add({ type: 'PLAIN_AXES', location: [0, 0, 0.42] });
const tgt = C.active_object;
tgt.name = 'FocusTarget';

addArea('KeyWarm', [-2.6, -2.8, 2.3], [0, 0, 0.42], 140, 1.8, [1.0, 0.90, 0.76]);
addArea('RimCool', [2.8, 2.6, 2.6], [0, 0, 0.42], 190, 2.2, [0.58, 0.78, 1.0]);
addArea('FillSoft', [3.0, -1.8, 1.1], [0, 0, 0.42], 55, 2.5, [0.85, 0.88, 1.0]);
// Dramatic overhead pool light onto the Event Horizon throat
addArea('TopSpot', [0.0, 0.0, 3.0], [0, 0, 0.42], 80, 0.85, [1.0, 0.94, 0.84]);

// Camera with smooth 360° orbit keyframes (288 frames = 12.0s @ 24fps)
bpy.ops.object.camera_add({ location: [0, -4.1, 1.55] });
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
  const r = 3.95 + 0.25 * Math.sin(ang * 2.0);
  const z = 1.48 + 0.34 * Math.sin(ang + 0.4);
  cam.location = [r * Math.cos(ang), r * Math.sin(ang), z];
  cam.keyframe_insert('location', { frame: f });
}
// Close exact loop at frame 289
cam.location = [3.95 * Math.cos(-Math.PI * 0.5), 3.95 * Math.sin(-Math.PI * 0.5), 1.48 + 0.34 * Math.sin(0.4)];
cam.keyframe_insert('location', { frame: 289 });

// Enable EEVEE raytracing so smoked-obsidian glass refracts beautifully later
C.scene.eevee.use_raytracing = true;
C.scene.eevee.taa_render_samples = 48;

// Render Cycles GPU hero still at frame 37 (dramatic 3/4 hero showing plaque + throat + rings!)
C.scene.frame_set(25);
C.scene.render.engine = 'CYCLES';
C.scene.cycles.device = 'GPU';
C.scene.cycles.samples = 96;
C.scene.cycles.use_denoising = true;

await ba.session.save({ path: BLEND });
const still = await ba.render.frame({ path: HERO_PNG, device: 'GPU', percentage: 100 });
return { minZ, hero_luma: still.stats.mean_luma, hero_path: HERO_PNG, blend: BLEND, warnings: still.warnings || [] };
