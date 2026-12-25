import bpy from 'bpy';

const ROOT = './project_prometheus/cinema';
const TEX_FIRST = ROOT + '/textures/vortex_0001.png';
const BLEND = ROOT + '/prometheus_liquid_gold.blend';

await ba.session.reset({ width: 1920, height: 1080, fps: 24 });

const scene = C.scene;
scene.render.engine = 'CYCLES';
scene.cycles.device = 'GPU';
scene.cycles.samples = 32;
scene.cycles.use_denoising = true;
scene.cycles.max_bounces = 6;
scene.frame_start = 1;
scene.frame_end = 240;
scene.view_settings.view_transform = 'AgX';
try { scene.view_settings.look = 'AgX - Punchy'; } catch (_) {}

// Load animated real Colab Navier-Stokes vorticity sequence
const img = D.images.load(TEX_FIRST);
img.source = 'SEQUENCE';
img.colorspace_settings.name = 'Non-Color';

const dispTex = D.textures.new('VortexDispTex', 'IMAGE');
dispTex.image = img;

// High-resolution 220x220 liquid-metal vortex relief surface
bpy.ops.mesh.primitive_grid_add({ x_subdivisions: 220, y_subdivisions: 220, size: 0.42, location: [0, 0, 0.015] });
const pool = C.active_object;
pool.name = 'LiquidGoldVortex';
for (const p of pool.data.polygons) p.use_smooth = true;

const mod = pool.modifiers.new('VortexDisplace', 'DISPLACE');
mod.texture = dispTex;
mod.texture_coords = 'UV';
mod.strength = 0.048;
mod.mid_level = 0.5;

// Rich dual-metal shader: deep obsidian-teal troughs -> glossy molten gold vortex peaks!
const mat = D.materials.new({ name: 'MoltenGoldFluid' });
mat.use_nodes = true;
const nt = mat.node_tree;
nt.nodes.clear();

const out = nt.nodes.new('ShaderNodeOutputMaterial');
const bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled');
bsdf.inputs['Metallic'].default_value = 0.96;
if (bsdf.inputs['Coat Weight']) bsdf.inputs['Coat Weight'].default_value = 0.75;
if (bsdf.inputs['Coat Roughness']) bsdf.inputs['Coat Roughness'].default_value = 0.06;

const texNode = nt.nodes.new('ShaderNodeTexImage');
texNode.image = img;
texNode.image_user.frame_duration = 240;
texNode.image_user.frame_start = 1;
texNode.image_user.frame_offset = 0;
texNode.image_user.use_auto_refresh = true;

const colRamp = nt.nodes.new('ShaderNodeValToRGB');
colRamp.color_ramp.elements[0].position = 0.15;
colRamp.color_ramp.elements[0].color = [0.02, 0.14, 0.22, 1.0];
colRamp.color_ramp.elements[1].position = 0.85;
colRamp.color_ramp.elements[1].color = [0.98, 0.74, 0.26, 1.0];
const mid = colRamp.color_ramp.elements.new(0.5);
mid.color = [0.16, 0.18, 0.22, 1.0];

const roughMap = nt.nodes.new('ShaderNodeMapRange');
roughMap.inputs['From Min'].default_value = 0.0;
roughMap.inputs['From Max'].default_value = 1.0;
roughMap.inputs['To Min'].default_value = 0.08;
roughMap.inputs['To Max'].default_value = 0.24;

const bump = nt.nodes.new('ShaderNodeBump');
bump.inputs['Strength'].default_value = 0.42;
bump.inputs['Distance'].default_value = 0.006;

nt.links.new(texNode.outputs['Color'], colRamp.inputs['Fac']);
nt.links.new(colRamp.outputs['Color'], bsdf.inputs['Base Color']);
nt.links.new(texNode.outputs['Color'], roughMap.inputs['Value']);
nt.links.new(roughMap.outputs['Result'], bsdf.inputs['Roughness']);
nt.links.new(texNode.outputs['Color'], bump.inputs['Height']);
nt.links.new(bump.outputs['Normal'], bsdf.inputs['Normal']);
nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface']);
pool.data.materials.append(mat);

// Beveled obsidian gallery rim framing the liquid pool
bpy.ops.mesh.primitive_plane_add({ size: 2.6, location: [0, 0, 0] });
const floor = C.active_object;
floor.name = 'GalleryFloor';
const fMat = D.materials.new({ name: 'DarkObsidian' });
fMat.use_nodes = true;
const fb = fMat.node_tree.nodes.get('Principled BSDF');
fb.inputs['Base Color'].default_value = [0.012, 0.015, 0.022, 1.0];
fb.inputs['Metallic'].default_value = 0.4;
fb.inputs['Roughness'].default_value = 0.35;
floor.data.materials.append(fMat);

// Moody world
const world = scene.world || D.worlds.new('LiquidWorld');
scene.world = world;
world.use_nodes = true;
const bg = world.node_tree.nodes.get('Background');
if (bg) {
  bg.inputs['Color'].default_value = [0.010, 0.014, 0.022, 1.0];
  bg.inputs['Strength'].default_value = 0.45;
}

function aimAt(obj, target) {
  const dx = target[0] - obj.location[0];
  const dy = target[1] - obj.location[1];
  const dz = target[2] - obj.location[2];
  obj.rotation_euler = [Math.atan2(Math.hypot(dx, dy), -dz), 0, Math.atan2(dy, dx) - Math.PI * 0.5];
}
function addArea(name, loc, energy, size, color) {
  bpy.ops.object.light_add({ type: 'AREA', location: loc });
  const l = C.active_object;
  l.name = name; l.data.energy = energy; l.data.size = size; l.data.color = color;
  aimAt(l, [0, 0, 0.018]);
}
addArea('KeyGold', [0.42, -0.35, 0.22], 14.0, 0.32, [1.0, 0.84, 0.52]);
addArea('RimCyan', [-0.42, 0.38, 0.19], 12.0, 0.36, [0.38, 0.86, 1.0]);
addArea('FillSoft', [0.0, 0.0, 0.65], 4.0, 0.60, [0.95, 0.96, 1.0]);

// Sweeping cinema camera orbit over the molten eddies
bpy.ops.object.empty_add({ type: 'PLAIN_AXES', location: [0, 0, 0.015] });
const target = C.active_object;
target.name = 'PoolTarget';
bpy.ops.object.camera_add({ location: [0.34, -0.38, 0.26] });
const cam = C.active_object;
cam.name = 'CinemaCam';
cam.data.lens = 48;
scene.camera = cam;
const tr = cam.constraints.new('TRACK_TO');
tr.target = target; tr.track_axis = 'TRACK_NEGATIVE_Z'; tr.up_axis = 'UP_Y';

const kfs = [
  { f: 1,   loc: [0.34, -0.38, 0.25] },
  { f: 120, loc: [-0.05, -0.32, 0.36] },
  { f: 240, loc: [-0.36, -0.28, 0.24] }
];
for (const k of kfs) {
  scene.frame_set(k.f);
  cam.location = k.loc;
  cam.keyframe_insert('location', { frame: k.f });
}
scene.frame_set(90);
await ba.session.save({ path: BLEND });
return { saved: BLEND, verts: pool.data.vertices.length };
