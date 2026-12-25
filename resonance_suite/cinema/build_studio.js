import bpy from 'bpy';

const ROOT = './resonance_suite/cinema';
const GLB = './resonance_suite/cad/chladni_rig.glb';
const TEX_FIRST = ROOT + '/textures/sand_0001.png';
const BLEND = ROOT + '/resonance_studio.blend';

await ba.session.reset({ width: 1280, height: 720, fps: 24 });

// Configure Cycles GPU with denoising
const scene = C.scene;
scene.render.engine = 'CYCLES';
scene.cycles.device = 'GPU';
scene.cycles.samples = 24;
scene.cycles.use_denoising = true;
scene.cycles.max_bounces = 6;
scene.cycles.diffuse_bounces = 3;
scene.cycles.glossy_bounces = 4;
scene.frame_start = 1;
scene.frame_end = 360;
scene.view_settings.view_transform = 'AgX';
try { scene.view_settings.look = 'AgX - Punchy'; } catch (_) {}

// Import Sculta watertight Chladni Exciter Rig (meters: 200mm plate = 0.20m)
bpy.ops.import_scene.gltf({ filepath: GLB });

// Dark obsidian studio cyclorama tabletop at z = 0
bpy.ops.mesh.primitive_plane_add({ size: 2.8, location: [0, 0, 0] });
const table = C.active_object;
table.name = 'StudioTable';
const tableMat = D.materials.new({ name: 'ObsidianTable' });
tableMat.use_nodes = true;
const tBsdf = tableMat.node_tree.nodes.get('Principled BSDF');
tBsdf.inputs['Base Color'].default_value = [0.018, 0.022, 0.030, 1.0];
tBsdf.inputs['Metallic'].default_value = 0.35;
tBsdf.inputs['Roughness'].default_value = 0.42;
table.data.materials.append(tableMat);

// Enhance imported brass & anodized materials for studio cinema contrast
for (const mat of D.materials) {
  if (!mat.use_nodes) continue;
  const bsdf = mat.node_tree.nodes.get('Principled BSDF');
  if (!bsdf) continue;
  const nm = mat.name.toLowerCase();
  if (nm.includes('brushed_brass')) {
    bsdf.inputs['Base Color'].default_value = [0.42, 0.30, 0.11, 1.0];
    bsdf.inputs['Metallic'].default_value = 0.94;
    bsdf.inputs['Roughness'].default_value = 0.30;
  } else if (nm.includes('polished_brass')) {
    bsdf.inputs['Base Color'].default_value = [0.88, 0.68, 0.28, 1.0];
    bsdf.inputs['Metallic'].default_value = 0.96;
    bsdf.inputs['Roughness'].default_value = 0.14;
  } else if (nm.includes('anodized')) {
    bsdf.inputs['Base Color'].default_value = [0.04, 0.05, 0.07, 1.0];
    bsdf.inputs['Metallic'].default_value = 0.80;
    bsdf.inputs['Roughness'].default_value = 0.32;
  }
}

// Create animated sand-dune overlay plane (0.194 x 0.194 m at z = 0.0662 m)
bpy.ops.mesh.primitive_plane_add({ size: 0.194, location: [0, 0, 0.06625] });
const sandPlane = C.active_object;
sandPlane.name = 'ChladniSandOverlay';

const sandMat = D.materials.new({ name: 'QuartzSandAnimated' });
sandMat.use_nodes = true;
const nt = sandMat.node_tree;
nt.nodes.clear();

const outNode = nt.nodes.new('ShaderNodeOutputMaterial');
const bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled');
bsdf.inputs['Base Color'].default_value = [0.98, 0.84, 0.52, 1.0];
bsdf.inputs['Metallic'].default_value = 0.18;
bsdf.inputs['Roughness'].default_value = 0.32;
bsdf.inputs['Emission Color'].default_value = [1.0, 0.82, 0.44, 1.0];
bsdf.inputs['Emission Strength'].default_value = 0.72;

const texNode = nt.nodes.new('ShaderNodeTexImage');
const img = D.images.load(TEX_FIRST);
img.source = 'SEQUENCE';
img.colorspace_settings.name = 'Non-Color';
texNode.image = img;
texNode.image_user.frame_duration = 360;
texNode.image_user.frame_start = 1;
texNode.image_user.frame_offset = 0;
texNode.image_user.use_auto_refresh = true;
texNode.extension = 'CLIP';

const bumpNode = nt.nodes.new('ShaderNodeBump');
bumpNode.inputs['Strength'].default_value = 0.72;
bumpNode.inputs['Distance'].default_value = 0.0028;

const ramp = nt.nodes.new('ShaderNodeValToRGB');
ramp.color_ramp.elements[0].position = 0.05;
ramp.color_ramp.elements[0].color = [0.0, 0.0, 0.0, 1.0];
ramp.color_ramp.elements[1].position = 0.55;
ramp.color_ramp.elements[1].color = [1.0, 1.0, 1.0, 1.0];

nt.links.new(texNode.outputs['Color'], ramp.inputs['Fac']);
nt.links.new(ramp.outputs['Color'], bsdf.inputs['Alpha']);
nt.links.new(texNode.outputs['Color'], bumpNode.inputs['Height']);
nt.links.new(bumpNode.outputs['Normal'], bsdf.inputs['Normal']);
nt.links.new(bsdf.outputs['BSDF'], outNode.inputs['Surface']);
sandPlane.data.materials.append(sandMat);

// Moody dark museum world
const world = scene.world || D.worlds.new('StudioWorld');
scene.world = world;
world.use_nodes = true;
const bg = world.node_tree.nodes.get('Background');
if (bg) {
  bg.inputs['Color'].default_value = [0.012, 0.016, 0.024, 1.0];
  bg.inputs['Strength'].default_value = 0.45;
}

// Helper to aim objects cleanly at target
function aimAt(obj, target) {
  const dx = target[0] - obj.location[0];
  const dy = target[1] - obj.location[1];
  const dz = target[2] - obj.location[2];
  const distXY = Math.hypot(dx, dy);
  const rotX = Math.atan2(distXY, -dz);
  const rotZ = Math.atan2(dy, dx) - Math.PI * 0.5;
  obj.rotation_euler = [rotX, 0, rotZ];
}

// 3-point museum studio Area lighting
function addArea(name, loc, energy, size, color) {
  bpy.ops.object.light_add({ type: 'AREA', location: loc });
  const l = C.active_object;
  l.name = name;
  l.data.energy = energy;
  l.data.size = size;
  l.data.color = color;
  aimAt(l, [0, 0, 0.066]);
  return l;
}

// Grazing warm amber key light (sculpts crisp sand dune micro-shadows!)
addArea('KeyWarm', [0.36, -0.32, 0.24], 9.5, 0.24, [1.0, 0.84, 0.58]);
// Cool cyan-slate rim light highlighting beveled brass edges
addArea('RimCool', [-0.34, 0.36, 0.22], 7.0, 0.28, [0.58, 0.82, 1.0]);
// Soft overhead museum fill
addArea('FillTop', [0.0, 0.0, 0.62], 3.8, 0.55, [0.95, 0.94, 0.92]);

// Target empty for silky Track-To camera orbit
bpy.ops.object.empty_add({ type: 'PLAIN_AXES', location: [0, 0, 0.060] });
const targetEmpty = C.active_object;
targetEmpty.name = 'CamTarget';

bpy.ops.object.camera_add({ location: [0.24, -0.30, 0.24] });
const cam = C.active_object;
cam.name = 'HeroCam';
cam.data.lens = 50;
cam.data.dof.use_dof = false;
scene.camera = cam;

const track = cam.constraints.new('TRACK_TO');
track.target = targetEmpty;
track.track_axis = 'TRACK_NEGATIVE_Z';
track.up_axis = 'UP_Y';

// Smooth 360-frame cinematic orbit keyframes (hero macro -> high showcase -> rim sweep)
const kf = [
  { f: 1,   loc: [0.22, -0.29, 0.23] },
  { f: 90,  loc: [0.16, -0.25, 0.31] },
  { f: 180, loc: [0.02, -0.14, 0.36] },
  { f: 270, loc: [-0.18, -0.21, 0.29] },
  { f: 360, loc: [-0.26, -0.18, 0.22] }
];
for (const k of kf) {
  scene.frame_set(k.f);
  cam.location = k.loc;
  cam.keyframe_insert('location', { frame: k.f });
}
scene.frame_set(180);

await ba.session.save({ path: BLEND });
return { saved: BLEND, objects: D.objects.length, gpu: (await ba.session.info({})).gpu };
