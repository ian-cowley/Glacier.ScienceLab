import bpy from 'bpy';

const ROOT = './project_genesis/cinema';
const PEDESTAL_GLB = './project_genesis/cad/specimen_pedestal.glb';
const FOSSIL_OBJ = ROOT + '/genesis_spacetime_fossil.obj';
const BLEND = ROOT + '/genesis_museum_turntable.blend';

await ba.session.reset({ width: 1920, height: 1080, fps: 24 });

const scene = C.scene;
scene.render.engine = 'CYCLES';
scene.cycles.device = 'GPU';
scene.cycles.samples = 32;
scene.cycles.use_denoising = true;
scene.cycles.max_bounces = 6;
scene.frame_start = 1;
scene.frame_end = 288;
scene.view_settings.view_transform = 'AgX';
try { scene.view_settings.look = 'AgX - Punchy'; } catch (_) {}

// Import Sculta Museum Specimen Pedestal
bpy.ops.import_scene.gltf({ filepath: PEDESTAL_GLB });

// Import 4D Lenia Spacetime Fossil sculpture (resting at z = 0.038 m)
bpy.ops.wm.obj_import({ filepath: FOSSIL_OBJ });
let fossil = null;
for (const obj of D.objects) {
  if (obj.type === 'MESH' && obj.name.toLowerCase().includes('genesis_spacetime_fossil')) {
    fossil = obj;
    break;
  }
}
if (!fossil) {
  fossil = C.selected_objects[0];
}
fossil.name = 'SpacetimeFossil';

// Smooth shading on organic sculpture
for (const poly of fossil.data.polygons) { poly.use_smooth = true; }

// Bioluminescent layered height-gradient PBR shader (deep oceanic cyan at birth -> warm amber-gold at maturity)
const mat = D.materials.new({ name: 'SpacetimeAmberCoral' });
mat.use_nodes = true;
const nt = mat.node_tree;
nt.nodes.clear();

const out = nt.nodes.new('ShaderNodeOutputMaterial');
const bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled');
bsdf.inputs['Metallic'].default_value = 0.18;
bsdf.inputs['Roughness'].default_value = 0.22;
if (bsdf.inputs['Coat Weight']) bsdf.inputs['Coat Weight'].default_value = 0.85;
if (bsdf.inputs['Coat Roughness']) bsdf.inputs['Coat Roughness'].default_value = 0.08;
bsdf.inputs['Emission Strength'].default_value = 0.55;

const texCoord = nt.nodes.new('ShaderNodeTexCoord');
const sep = nt.nodes.new('ShaderNodeSeparateXYZ');
const mapR = nt.nodes.new('ShaderNodeMapRange');
mapR.inputs['From Min'].default_value = 0.038;
mapR.inputs['From Max'].default_value = 0.130;

const ramp = nt.nodes.new('ShaderNodeValToRGB');
ramp.color_ramp.elements[0].position = 0.0;
ramp.color_ramp.elements[0].color = [0.04, 0.36, 0.48, 1.0];
ramp.color_ramp.elements[1].position = 1.0;
ramp.color_ramp.elements[1].color = [0.98, 0.72, 0.26, 1.0];
const mid = ramp.color_ramp.elements.new(0.48);
mid.color = [0.16, 0.72, 0.68, 1.0];

nt.links.new(texCoord.outputs['Object'], sep.inputs['Vector']);
nt.links.new(sep.outputs['Z'], mapR.inputs['Value']);
nt.links.new(mapR.outputs['Result'], ramp.inputs['Fac']);
nt.links.new(ramp.outputs['Color'], bsdf.inputs['Base Color']);
nt.links.new(ramp.outputs['Color'], bsdf.inputs['Emission Color']);
nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface']);

fossil.data.materials.clear();
fossil.data.materials.append(mat);

// Sleek dark obsidian gallery floor at z = 0
bpy.ops.mesh.primitive_plane_add({ size: 3.0, location: [0, 0, 0] });
const floor = C.active_object;
floor.name = 'GalleryFloor';
const floorMat = D.materials.new({ name: 'GalleryObsidian' });
floorMat.use_nodes = true;
const fb = floorMat.node_tree.nodes.get('Principled BSDF');
fb.inputs['Base Color'].default_value = [0.015, 0.019, 0.028, 1.0];
fb.inputs['Metallic'].default_value = 0.35;
fb.inputs['Roughness'].default_value = 0.32;
floor.data.materials.append(floorMat);

// Moody museum world
const world = scene.world || D.worlds.new('MuseumWorld');
scene.world = world;
world.use_nodes = true;
const bg = world.node_tree.nodes.get('Background');
if (bg) {
  bg.inputs['Color'].default_value = [0.008, 0.012, 0.020, 1.0];
  bg.inputs['Strength'].default_value = 0.38;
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
  l.name = name;
  l.data.energy = energy;
  l.data.size = size;
  l.data.color = color;
  aimAt(l, [0, 0, 0.075]);
}
addArea('KeyWarm', [0.36, -0.32, 0.30], 11.0, 0.24, [1.0, 0.82, 0.54]);
addArea('RimCyan', [-0.36, 0.34, 0.24], 9.0, 0.28, [0.42, 0.88, 1.0]);
addArea('FillTop', [0.0, -0.10, 0.56], 3.5, 0.45, [0.92, 0.94, 0.98]);

// Smooth 360-degree camera turntable rig around sculpture center (0, 0, 0.072)
bpy.ops.object.empty_add({ type: 'PLAIN_AXES', location: [0, 0, 0.072] });
const pivot = C.active_object;
pivot.name = 'TurntablePivot';

bpy.ops.object.camera_add({ location: [0.0, -0.34, 0.145] });
const cam = C.active_object;
cam.name = 'MuseumCam';
cam.data.lens = 55;
cam.parent = pivot;
const track = cam.constraints.new('TRACK_TO');
track.target = pivot;
track.track_axis = 'TRACK_NEGATIVE_Z';
track.up_axis = 'UP_Y';
scene.camera = cam;

// 360-deg linear rotation over 288 frames
pivot.rotation_euler = [0, 0, 0];
pivot.keyframe_insert('rotation_euler', { frame: 1 });
pivot.rotation_euler = [0, 0, Math.PI * 2.0];
pivot.keyframe_insert('rotation_euler', { frame: 289 });
if (pivot.animation_data && pivot.animation_data.action) {
  for (const fc of pivot.animation_data.action.fcurves || []) {
    for (const kp of fc.keyframe_points || []) {
      kp.interpolation = 'LINEAR';
    }
  }
}

scene.frame_set(28);
await ba.session.save({ path: BLEND });
return { saved: BLEND, fossil_verts: fossil.data.vertices.length, fossil_faces: fossil.data.polygons.length };
