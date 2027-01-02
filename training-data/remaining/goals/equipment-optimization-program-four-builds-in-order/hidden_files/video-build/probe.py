import os, sys
src = open('build_all.py').read().replace("bpy.ops.render.render(animation=True)", "print('CAMROT', [round(math.degrees(a),1) for a in bpy.context.scene.camera.rotation_euler], 'CAMLOC', [round(v,2) for v in bpy.context.scene.camera.location])")
exec(compile(src, 'build_all.py', 'exec'))
