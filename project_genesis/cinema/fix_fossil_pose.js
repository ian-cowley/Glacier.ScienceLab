import bpy from 'bpy';

const ROOT = './project_genesis/cinema';
const BLEND = ROOT + '/genesis_museum_turntable.blend';

await ba.session.open({ path: BLEND });

const scene = C.scene;
const fossil = D.objects.get('SpacetimeFossil');
fossil.rotation_euler = [0, 0, 0];
fossil.location = [0, 0, 0];

// Pull camera slightly back & raise slightly so entire pedestal + plaque + 92mm tall fossil are framed luxuriously
const cam = D.objects.get('MuseumCam');
const pivot = D.objects.get('TurntablePivot');
pivot.location = [0, 0, 0.070];
cam.location = [0.0, -0.36, 0.145];
cam.data.lens = 50;

// Re-link shader color ramp to world Z cleanly since object rotation is now identity
const mat = D.materials.get('SpacetimeAmberCoral');
if (mat && mat.use_nodes) {
  const b = mat.node_tree.nodes.get('Principled BSDF');
  if (b) b.inputs['Emission Strength'].default_value = 0.72;
}

scene.frame_set(28);
await ba.session.save({ path: BLEND });
return { fossil_rot: Array.from(fossil.rotation_euler), fossil_loc: Array.from(fossil.location), fossil_dim: Array.from(fossil.dimensions) };
