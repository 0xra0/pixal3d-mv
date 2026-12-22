"""Bake a FloodDiffusion2 or Kimodo SOMA BVH onto a Mixamo humanoid in Blender."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def check_rig(rig):
    if rig.suffix.lower() != ".glb" or not rig.is_file():
        raise SystemExit(f"Expected a rigged GLB: {rig}")
    blender = os.environ.get("BLENDER_BIN", "blender")
    if not shutil.which(blender):
        raise SystemExit("Install Blender or set BLENDER_BIN to its executable")
    return blender


def retarget(name, rig, motion, comfy):
    blender = check_rig(rig)
    if motion.suffix.lower() != ".bvh" or not motion.is_file():
        raise SystemExit(f"Expected a FloodDiffusion2 or Kimodo SOMA BVH: {motion}")
    root = Path(comfy) / "output/Retarget" / name
    root.mkdir(parents=True, exist_ok=True)
    clip = Path(tempfile.mkdtemp(prefix="run_", dir=root)) / name
    cmd = [blender, "-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
           "--python", str(Path(__file__).resolve()), "--", str(rig.resolve()), str(motion.resolve()),
           str(clip.resolve())]
    result = subprocess.run(cmd)
    if result.returncode or not all(clip.with_suffix(ext).is_file() for ext in (".glb", ".blend")):
        raise SystemExit("Retarget failed. Check the Blender output above.")
    print("  Blender:", clip.with_suffix(".blend"))
    print("  Animated GLB:", clip.with_suffix(".glb"))


def bone_map(armature):
    return {b.name.split(":")[-1]: b for b in armature.pose.bones}


def source_bones(armature):
    bones = bone_map(armature)
    if {"Root", "Spine1", "Spine2", "Chest", "Neck1", "LeftShin", "RightShin"} <= bones.keys():
        # SOMA names the thigh Leg and the calf Shin. Map simultaneously so
        # the original Leg and Spine1 transforms are still available.
        names = {"Spine1": "Spine", "Spine2": "Spine1", "Chest": "Spine2", "Neck1": "Neck"}
        for side in ("Left", "Right"):
            names[side + "Leg"] = side + "UpLeg"
            names[side + "Shin"] = side + "Leg"
        return {names.get(key, key): bone for key, bone in bones.items()}
    return bones


def check_humanoid(bones):
    chains = [["Hips", "Spine", "Head"]]
    for side in ("Left", "Right"):
        chains.append(["Spine", side + "Arm", side + "ForeArm", side + "Hand"])
        chains.append(["Hips", side + "UpLeg", side + "Leg", side + "Foot"])
    for chain in chains:
        for parent, child in zip(chain, chain[1:]):
            if child not in bones or parent not in bones or bones[parent] not in bones[child].parent_recursive:
                raise ValueError(f"Expected {child} under {parent}. Use a humanoid rigged with --bones mixamo.")


def bake(source, rig, scene):
    import bpy
    from mathutils import Matrix, Quaternion, Vector

    src, dst = source_bones(source), bone_map(rig)
    check_humanoid(src)
    check_humanoid(dst)
    if not {"Neck", "LeftToeBase", "RightToeBase"} <= src.keys():
        raise ValueError("Expected a BVH with neck and toe joints")
    # SkinTokens can assign Mixamo labels even to quadrupeds.
    head = rig.matrix_world @ dst["Head"].bone.head_local
    shoulders = [rig.matrix_world @ dst[side + "Arm"].bone.head_local for side in ("Left", "Right")]
    if head.z <= max(p.z for p in shoulders) or not shoulders[0].x > head.x > shoulders[1].x:
        raise ValueError("Expected an upright SkinTokens humanoid with its head above and between the arms")
    mapped = [key for key in src if key in dst]
    rest = {key: (rig.matrix_world @ dst[key].bone.matrix_local).to_quaternion() for key in mapped}
    inverse = {key: (source.matrix_world @ src[key].bone.matrix_local).to_quaternion().inverted()
               for key in mapped}
    # A pose and T pose rigs need different arm offsets. Use rest joint positions
    # instead of Blender's bone tails, whose length and roll depend on the importer.
    def segment(obj, bones, start, end):
        return obj.matrix_world.to_3x3() @ (bones[end].bone.head_local - bones[start].bone.head_local)

    first, last = map(int, source.animation_data.action.frame_range)
    scene.frame_start, scene.frame_end = first, last
    scene.frame_set(first)
    # Some HumanML3D clips reverse depth while keeping left and right intact.
    # The FloodDiffusion2 BVH starts facing -Y in Blender. Check both toes and the head.
    def points_back(a, b):
        offset = source.matrix_world.to_3x3() @ (src[b].head - src[a].head)
        return offset.y > 0

    reverse = (points_back("Neck", "Head") and
               all(points_back(side + "Foot", side + "ToeBase") for side in ("Left", "Right")))
    depth = Matrix.Diagonal((1, -1 if reverse else 1, 1))
    if reverse:
        print("Correcting reversed depth in the BVH pose")
    align = {key: Quaternion() for key in mapped}
    for side in ("Left", "Right"):
        for start, end in (("Arm", "ForeArm"), ("ForeArm", "Hand"), ("UpLeg", "Leg"), ("Leg", "Foot")):
            a, b = side + start, side + end
            align[a] = segment(rig, dst, a, b).rotation_difference(depth @ segment(source, src, a, b))
        align[side + "Hand"] = align[side + "ForeArm"]
    if reverse:
        for a, b in (("Neck", "Head"), ("LeftFoot", "LeftToeBase"), ("RightFoot", "RightToeBase")):
            axis = segment(source, src, a, b)
            align[a] = align[b] = axis.rotation_difference(depth @ axis)

    def leg_length(obj, bones):
        return sum(segment(obj, bones, side + a, side + b).length for side in ("Left", "Right")
                   for a, b in (("UpLeg", "Leg"), ("Leg", "Foot")))

    scale = leg_length(rig, dst) / leg_length(source, src)
    hip_space = (rig.matrix_world @ dst["Hips"].bone.matrix_local).to_3x3().inverted()
    names = {dst[key].name: key for key in mapped}
    parents = {key: next((names[b.name] for b in dst[key].parent_recursive if b.name in names), None)
               for key in mapped}
    meshes = [o for o in scene.objects if o.type == "MESH" and o.find_armature() == rig]
    floor = min((o.matrix_world @ Vector(v)).z for o in meshes for v in o.bound_box)
    for frame in range(first, last + 1):
        scene.frame_set(frame)
        hip = source.matrix_world @ src["Hips"].head
        if frame == first:
            origin = hip.copy()
        dst["Hips"].location = hip_space @ depth @ ((hip - origin) * scale)
        # Convert world-space motion into local keys relative to the target bind pose.
        delta = {}
        for key in mapped:
            q = (source.matrix_world @ src[key].matrix).to_quaternion() @ inverse[key]
            if reverse:
                q = (depth @ q.to_matrix() @ depth).to_quaternion()
            delta[key] = q @ align[key]
        delta[None] = Quaternion()
        for key in mapped:
            bone = dst[key]
            q = rest[key].inverted() @ delta[parents[key]].inverted() @ delta[key] @ rest[key]
            if q.dot(bone.rotation_quaternion) < 0:
                q.negate()
            bone.rotation_mode = "QUATERNION"
            bone.rotation_quaternion = q
            bone.keyframe_insert("rotation_quaternion", frame=frame)
        # Preserve jumps while lifting any penetration below the bind-pose floor.
        bpy.context.view_layer.update()
        low = min((o.matrix_world @ Vector(v)).z for o in meshes for v in o.bound_box)
        if low < floor:
            dst["Hips"].location += hip_space @ Vector((0, 0, floor - low))
        dst["Hips"].keyframe_insert("location", frame=frame)
    print(f"Baked {len(mapped)} joints over {last - first + 1} frames at {scene.render.fps} fps")


def blender_main(rig_file, motion, clip):
    import bpy
    from mathutils import Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    bpy.ops.import_scene.gltf(filepath=str(rig_file), import_pack_images=True)
    rigs = [o for o in scene.objects if o.type == "ARMATURE"]
    if len(rigs) != 1 or not any(o.type == "MESH" and o.find_armature() == rigs[0] for o in scene.objects):
        raise ValueError("Expected a GLB with one armature and a skinned mesh")
    rig = rigs[0]
    rig.animation_data_clear()
    for bone in rig.pose.bones:
        bone.matrix_basis.identity()
    bpy.ops.import_anim.bvh(filepath=str(motion), global_scale=0.01, update_scene_fps=True,
                            axis_forward="-Z", axis_up="Y")
    source = bpy.context.object
    bake(source, rig, scene)
    bpy.data.objects.remove(source, do_unlink=True)
    rig.animation_data.action.name = clip.name
    scene.frame_set(scene.frame_start)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = rig
    colored = any(o.type == "MESH" and o.data.color_attributes for o in scene.objects)
    textured = any(im.packed_file for im in bpy.data.images)
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.overlay.show_overlays = False
            space.shading.color_type = "VERTEX" if colored and not textured else "TEXTURE"
            region = space.region_3d
            region.view_location = rig.matrix_world @ bone_map(rig)["Hips"].head
            region.view_rotation = Vector((-0.25, 1, -0.08)).to_track_quat("-Z", "Y")
            region.view_distance = rig.dimensions.z * 1.9
    bpy.ops.export_scene.gltf(filepath=str(clip.with_suffix(".glb")), export_format="GLB",
                              export_animation_mode="ACTIVE_ACTIONS", export_frame_range=True,
                              export_anim_slide_to_zero=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(clip.with_suffix(".blend")))


if __name__ == "__main__":
    blender_main(*map(Path, sys.argv[sys.argv.index("--") + 1:]))
