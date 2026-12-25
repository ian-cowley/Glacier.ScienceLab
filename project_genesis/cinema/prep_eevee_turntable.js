import bpy from 'bpy';

const ROOT = './project_genesis/cinema';
const BLEND = ROOT + '/genesis_museum_turntable.blend';

await ba.session.open({ path: BLEND });
const scene = C.scene;
scene.render.engine = 'BLENDER_EEVEE';
scene.render.resolution_x = 1920;
scene.render.resolution_y = 1080;
scene.render.resolution_percentage = 100;
scene.eevee.taa_render_samples = 32;
await ba.session.save({ path: BLEND });
return { engine: scene.render.engine, frames: scene.frame_end };
