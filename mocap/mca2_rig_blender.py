"""Blender 4.5 script: normalise a user's rigged FBX for MoCapAnything V2 preprocessing.

    blender -b --factory-startup --python mca2_rig_blender.py -- IN.fbx OUT_DIR NAME

MCA2's rig preprocessing expects the 3ds Max FBX import convention of its
training data: armature data Y-up in centimetres, the object rotated +90 degrees
about X and scaled 0.01, a skinned mesh, and an action on every FBX. This script
keeps deforming bones only (weights of removed bones move to the nearest kept
ancestor), replaces characters MCA2's BVH reader cannot keep in names, and writes
OUT_DIR/NAME.fbx plus OUT_DIR/NAME-Rest.fbx, both with a two-frame rest action,
and OUT_DIR/rig.json (bone names and the original-to-written name map).
"""

import json
import math
import re
import sys

import bpy
from mathutils import Matrix

MAX_BONES = 150


def fail(message):
    print('MCA2_RIG_ERROR ' + message, flush=True)
    raise SystemExit(2)


def activate(obj):
    if bpy.context.object and bpy.context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def apply_transforms(objects, location=False):
    for obj in objects:
        activate(obj)
        bpy.ops.object.transform_apply(location=location, rotation=True, scale=True)


def skinned_meshes(armature):
    meshes = []
    for obj in bpy.data.objects:
        if obj.type != 'MESH' or not obj.data.vertices:
            continue
        if obj.parent == armature or any(m.type == 'ARMATURE' and m.object == armature for m in obj.modifiers):
            meshes.append(obj)
    return meshes


def keep_deforming(armature, meshes):
    """Keep skinned bones and their ancestors, then drop unskinned single-child roots."""
    bones = armature.data.bones
    weighted = set()
    for mesh in meshes:
        names = {group.index: group.name for group in mesh.vertex_groups}
        for vertex in mesh.data.vertices:
            weighted.update(names[item.group] for item in vertex.groups if item.weight > 0 and item.group in names)
    weighted &= {bone.name for bone in bones}
    if not weighted:
        fail('No bone carries skin weights. Bind the mesh to the armature first.')
    keep = set()
    for name in weighted:
        bone = bones[name]
        while bone is not None:
            keep.add(bone.name)
            bone = bone.parent
    while True:
        roots = [bone for bone in bones if bone.name in keep and (bone.parent is None or bone.parent.name not in keep)]
        kids = [child for child in roots[0].children if child.name in keep] if len(roots) == 1 else []
        if len(roots) == 1 and roots[0].name not in weighted and len(kids) == 1:
            keep.discard(roots[0].name)
        else:
            break
    target = {}
    for bone in bones:
        parent = bone
        while parent is not None and parent.name not in keep:
            parent = parent.parent
        target[bone.name] = parent.name if parent is not None else None
    for mesh in meshes:
        groups = mesh.vertex_groups
        for name in [group.name for group in groups if group.name in target and group.name not in keep]:
            destination = target[name]
            source = groups[name]
            if destination is not None:
                into = groups.get(destination) or groups.new(name=destination)
                for vertex in mesh.data.vertices:
                    for item in vertex.groups:
                        if item.group == source.index and item.weight > 0:
                            into.add([vertex.index], item.weight, 'ADD')
            groups.remove(source)
    activate(armature)
    for pose_bone in armature.pose.bones:
        for constraint in list(pose_bone.constraints):
            pose_bone.constraints.remove(constraint)
    bpy.ops.object.mode_set(mode='EDIT')
    edit = armature.data.edit_bones
    for bone in edit:
        if bone.name in keep:
            parent = bone.parent
            while parent is not None and parent.name not in keep:
                parent = parent.parent
            bone.use_connect = False
            bone.parent = parent
    for bone in [bone for bone in edit if bone.name not in keep]:
        edit.remove(bone)
    roots = [bone.name for bone in edit if bone.parent is None]
    bpy.ops.object.mode_set(mode='OBJECT')
    if len(roots) != 1:
        fail('The deforming bones must form one hierarchy with a single root bone; found ' + ', '.join(roots[:8]) + '.')
    if not 2 <= len(armature.data.bones) <= MAX_BONES:
        fail(f'Use a rig with 2-{MAX_BONES} deforming bones; this rig has {len(armature.data.bones)}.')


def rename(armature, meshes):
    mapping, used = {}, set()
    for bone in armature.data.bones:
        name = re.sub(r'[^A-Za-z0-9_.\-]', '_', bone.name.strip()) or 'bone'
        candidate, index = name, 1
        while candidate.lower() in used:
            index += 1
            candidate = f'{name}_{index}'
        used.add(candidate.lower())
        mapping[bone.name] = candidate
    for old, new in mapping.items():
        if old != new:
            armature.data.bones[old].name = new
    for mesh in meshes:
        for group in mesh.vertex_groups:
            if group.name in mapping and mapping[group.name] != group.name:
                group.name = mapping[group.name]
    return mapping


def key_rest(armature, name):
    armature.animation_data_create()
    armature.animation_data.action = bpy.data.actions.new(name)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, 2
    for pose_bone in armature.pose.bones:
        pose_bone.rotation_mode = 'QUATERNION'
        pose_bone.matrix_basis = Matrix.Identity(4)
        for frame in (1, 2):
            pose_bone.keyframe_insert('rotation_quaternion', frame=frame)
            pose_bone.keyframe_insert('location', frame=frame)


def export(armature, meshes, path):
    bpy.ops.object.select_all(action='DESELECT')
    armature.select_set(True)
    for mesh in meshes:
        mesh.select_set(True)
    bpy.context.view_layer.objects.active = armature
    bpy.ops.export_scene.fbx(filepath=path, use_selection=True, add_leaf_bones=False, bake_anim=True,
                             bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False,
                             object_types={'ARMATURE', 'MESH'}, apply_scale_options='FBX_SCALE_ALL')


def main():
    source, output, name = sys.argv[sys.argv.index('--') + 1:][:3]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        bpy.ops.import_scene.fbx(filepath=source, automatic_bone_orientation=False)
    except RuntimeError as error:
        fail('Blender could not import the FBX: ' + str(error).strip().splitlines()[-1])
    armatures = [obj for obj in bpy.data.objects if obj.type == 'ARMATURE' and obj.data.bones]
    if not armatures:
        fail('The FBX has no armature.')
    armature = max(armatures, key=lambda obj: len(obj.data.bones))
    meshes = skinned_meshes(armature)
    if not meshes:
        fail('The FBX needs a mesh skinned to its armature. MCA2 renders it once as the reference image.')
    for obj in list(bpy.data.objects):
        if obj != armature and obj not in meshes:
            bpy.data.objects.remove(obj, do_unlink=True)
    if armature.animation_data:
        armature.animation_data.action = None
    for pose_bone in armature.pose.bones:
        pose_bone.matrix_basis = Matrix.Identity(4)
    keep_deforming(armature, meshes)
    mapping = rename(armature, meshes)
    # Bake object transforms; meshes are detached so their world shape is kept.
    for mesh in meshes:
        world = mesh.matrix_world.copy()
        mesh.parent = None
        mesh.matrix_world = world
    apply_transforms([armature, *meshes], location=True)
    # Blender world is Z-up in metres. MCA2 data is Y-up in centimetres.
    convert = Matrix.Rotation(math.radians(-90.), 4, 'X') @ Matrix.Scale(100., 4)
    for obj in (armature, *meshes):
        obj.matrix_world = convert @ obj.matrix_world
    bpy.context.view_layer.update()
    apply_transforms([armature, *meshes], location=True)
    lowest = min((mesh.matrix_world @ vertex.co).y for mesh in meshes for vertex in mesh.data.vertices)
    for obj in (armature, *meshes):
        obj.location.y -= lowest
    bpy.context.view_layer.update()
    apply_transforms([armature, *meshes], location=True)
    for mesh in meshes:
        for modifier in [m for m in mesh.modifiers if m.type == 'ARMATURE']:
            mesh.modifiers.remove(modifier)
        modifier = mesh.modifiers.new('Armature', 'ARMATURE')
        modifier.object = armature
        mesh.parent = armature
        mesh.matrix_parent_inverse = armature.matrix_world.inverted()
    # Mimic a 3ds Max import: object rotated +90 about X and scaled 0.01.
    armature.matrix_world = Matrix.Rotation(math.radians(90.), 4, 'X') @ Matrix.Scale(.01, 4) @ armature.matrix_world
    bpy.context.view_layer.update()
    key_rest(armature, name + '-Rest')
    export(armature, meshes, f'{output}/{name}.fbx')
    export(armature, meshes, f'{output}/{name}-Rest.fbx')
    with open(f'{output}/rig.json', 'w', encoding='utf-8') as handle:
        json.dump(dict(bones=[bone.name for bone in armature.data.bones], names=mapping,
                       meshes=len(meshes), vertices=sum(len(m.data.vertices) for m in meshes)), handle)
    print('MCA2_RIG_OK', len(armature.data.bones), flush=True)


main()
