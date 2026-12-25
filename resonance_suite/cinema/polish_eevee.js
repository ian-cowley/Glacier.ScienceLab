import bpy from 'bpy';

const ROOT = './resonance_suite/cinema';
const BLEND = ROOT + '/resonance_studio.blend';

await ba.session.open({ path: BLEND });

const scene = C.scene;
// Switch cleanly to 1080p BLENDER_EEVEE per plan timing gate (Cycles OptiX was 2.13s/frame > 0.7s/frame)
scene.render.engine = 'BLENDER_EEVEE';
scene.render.resolution_x = 1920;
scene.render.resolution_y = 1080;
scene.render.resolution_percentage = 100;
scene.eevee.taa_render_samples = 32;

// Slightly richer burnished-brass vs luminous quartz-ivory contrast
const brassMat = D.materials.get('brushed_brass');
if (brassMat && brassMat.use_nodes) {
  const b = brassMat.node_tree.nodes.get('Principled BSDF');
  if (b) {
    b.inputs['Base Color'].default_value = [0.28, 0.19, 0.065, 1.0];
    b.inputs['Roughness'].default_value = 0.28;
  }
}
const sandMat = D.materials.get('QuartzSandAnimated');
if (sandMat && sandMat.use_nodes) {
  const b = sandMat.node_tree.nodes.get('Principled BSDF');
  if (b) {
    b.inputs['Base Color'].default_value = [1.0, 0.92, 0.68, 1.0];
    b.inputs['Emission Color'].default_value = [1.0, 0.87, 0.54, 1.0];
    b.inputs['Emission Strength'].default_value = 0.95;
  }
}

// Pull HeroCam back ~30% so the entire beveled square plate stays framed at every angle
const cam = D.objects.get('HeroCam');
cam.animation_data_clear();
const kf = [
  { f: 1,   loc: [0.30, -0.39, 0.29] },
  { f: 90,  loc: [0.21, -0.33, 0.39] },
  { f: 180, loc: [0.02, -0.22, 0.45] },
  { f: 270, loc: [-0.23, -0.29, 0.36] },
  { f: 360, loc: [-0.32, -0.24, 0.28] }
];
for (const k of kf) {
  scene.frame_set(k.f);
  cam.location = k.loc;
  cam.keyframe_insert('location', { frame: k.f });
}
scene.frame_set(130);

await ba.session.save({ path: BLEND });
return { saved: BLEND, engine: scene.render.engine, res: [scene.render.resolution_x, scene.render.resolution_y] };
