"""Build the MuJoCo model for an event.

Mirrors buildPhysicsXml() in the sandbox's app/src/game/game.js: strip visual
geoms, prune the meshes they were the only user of, pin the timestep, inject a
floor and a STAND keyframe. Differences, all deliberate: a lane or an open
stage instead of a square arena. The Vienna polygon additionally loads its
visible city as solid collision geometry (arena.vienna_city). The vendored MJCF still describes the sandbox's
position-servo robot; `compile_course` converts the 14 actuated joints to the
torque motors `arena.actuator` drives, so the built XML and the compiled
model disagree on purpose.

A stage holds a troupe (`compile_stage`): one robot per duck in one model, so
they share one physics and can push each other.
"""

import dataclasses
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence

import mujoco
import numpy as np

from .actuator import ARMATURE, FORCE_LIMIT, SOLIMP_FRICTION, SOLREF_FRICTION
from .assets import ASSET_ROOT
from .constants import DEFAULT_POSE, JOINT_NAMES, TIMESTEP
from .manifest import Manifest
from .timeline import Start

SPAWN_HEIGHT_M = 0.12  # matches the trunk_base pos in the vendored MJCF

RIG_XML = {
    "legs": ("legs", "robot_allcollisions.xml"),
}

WALL_THICKNESS_M = 0.05


def wall_boxes(course) -> list[tuple[str, tuple[float, float, float], tuple[float, float, float]]]:
    """The lane walls, as `(name, pos, half_extents)` in MJCF coordinates.

    One function, two consumers: it writes the MJCF the physics runs, and it is
    served to the page so the viewer can DRAW those walls rather than recompute
    where they ought to be. The walls are invisible by default and the physics
    is the only thing that feels them, so a second arithmetic in JavaScript
    would be a drawing that could silently disagree with what the robot hits.
    """
    if course.kind == "polygon":
        return []
    half_t = WALL_THICKNESS_M / 2
    half_h = course.wall_height_m / 2
    half_len = course.length_m / 2 + 0.5  # overrun past the finish line
    y_off = course.width_m / 2 + half_t
    return [
        (name, (half_len - 0.5, y, half_h), (half_len, half_t, half_h))
        for name, y in (("wall_left", y_off), ("wall_right", -y_off))
    ]


def ramp_dir(slope_deg: float) -> np.ndarray:
    """Unit vector up the lane. Progress along the course is a dot with this."""
    t = math.radians(slope_deg)
    return np.array([math.cos(t), 0.0, math.sin(t)])


def ramp_normal(slope_deg: float) -> np.ndarray:
    """Unit vector normal to the lane surface."""
    t = math.radians(slope_deg)
    return np.array([-math.sin(t), 0.0, math.cos(t)])


def _sub(parent: ET.Element, tag: str, **attrs) -> ET.Element:
    return ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items()})


def _strip_visuals(root: ET.Element) -> None:
    """Remove visual geoms, then the mesh assets nothing references any more.

    Visual meshes are irrelevant to the dynamics — every body carries an explicit
    <inertial>, and visual geoms are contype=0 conaffinity=0 — so dropping them
    cuts the assets dict from ~40 meshes to the ~10 the collision geoms use.
    """
    for parent in root.iter():
        for geom in [g for g in parent.findall("geom") if g.get("class") == "visual"]:
            parent.remove(geom)

    used = {g.get("mesh") for g in root.iter("geom") if g.get("mesh")}
    asset = root.find("asset")
    if asset is None:
        return
    for mesh in list(asset.findall("mesh")):
        name = mesh.get("name") or mesh.get("file", "").removesuffix(".stl")
        if name not in used:
            asset.remove(mesh)


def _slope_deg(course) -> float:
    """A lane tilts by what it declares; a stage is flat."""
    return course.slope_deg if course.kind == "lane" else 0.0


def _inject_studio_visuals(root: ET.Element, floor_geom: ET.Element | None) -> None:
    """Add skybox, directional/headlight illumination, and checkered floor for crisp MuJoCo renders."""
    visual = root.find("visual")
    if visual is None:
        visual = _sub(root, "visual")
    if visual.find("headlight") is None:
        _sub(visual, "headlight", diffuse="0.7 0.7 0.7", ambient="0.38 0.38 0.38", specular="0.1 0.1 0.1")
    if visual.find("rgba") is None:
        _sub(visual, "rgba", haze="0.15 0.25 0.35 1")

    asset = root.find("asset")
    if asset is None:
        asset = _sub(root, "asset")
    _sub(asset, "texture", type="skybox", builtin="gradient", rgb1="0.38 0.66 0.94", rgb2="0.80 0.90 0.98", width="512", height="3072")
    _sub(
        asset,
        "texture",
        type="2d",
        name="groundplane",
        builtin="checker",
        mark="edge",
        rgb1="0.22 0.34 0.46",
        rgb2="0.13 0.22 0.32",
        markrgb="0.85 0.85 0.85",
        width="300",
        height="300",
    )
    _sub(asset, "material", name="groundplane", texture="groundplane", texuniform="true", texrepeat="5 5", reflectance="0.2")

    _sub(
        asset,
        "texture",
        type="2d",
        name="vienna_plaza",
        builtin="checker",
        rgb1="0.46 0.44 0.39",
        rgb2="0.40 0.38 0.34",
        width="128",
        height="128",
    )
    _sub(asset, "material", name="vienna_plaza", texture="vienna_plaza", texuniform="true", texrepeat="2 2", reflectance="0.05")

    worldbody = root.find("worldbody")
    _sub(worldbody, "light", pos="4 -6 10", dir="-0.3 0.4 -1", diffuse="0.55 0.53 0.49", directional="true")
    _sub(worldbody, "light", pos="-6 6 8", dir="0.4 -0.4 -1", diffuse="0.22 0.25 0.30", directional="true")
    if floor_geom is not None:
        floor_geom.set("material", "groundplane")


def _inject_course(root: ET.Element, manifest: Manifest, *, strip_visuals: bool = True) -> None:
    """The floor inside one static rotated body, plus a lane's two side walls.

    A static body (no joint) leaves qpos untouched, so tilting the whole lane for
    a hill climb costs nothing in the keyframe. The walls are the referee: with wz
    pinned to zero, a policy that pulls to one side scrubs speed against them, so
    straightness is part of the time rather than a separate rule. A stage is the
    same floor with nothing else: an open space to perform in.
    """
    course = manifest.course
    worldbody = root.find("worldbody")
    # euler is RADIANS here: the vendored MJCF declares <compiler angle="radian">,
    # which this body inherits. Writing the degree value straight in would tilt
    # the lane by 8 radians for slope_deg = 8 — geometry that compiles cleanly
    # and is completely wrong.
    pitch = -math.radians(_slope_deg(course))
    body = _sub(worldbody, "body", name="course", euler=f"0 {pitch} 0")

    floor_geom = _sub(body, "geom", name="floor", type="plane", size="0 0 0.05", pos="0 0 0")
    if not strip_visuals:
        _inject_studio_visuals(root, floor_geom if course.kind != "polygon" else None)
    if course.kind == "polygon":
        if not strip_visuals:
            floor_geom.set("material", "vienna_plaza")
        from .vienna_city import inject_city
        inject_city(root)
        return
    if course.kind == "stage":
        return

    for name, pos, size in wall_boxes(course):
        _sub(
            body,
            "geom",
            name=name,
            type="box",
            pos=" ".join(str(v) for v in pos),
            size=" ".join(str(v) for v in size),
        )


def _inject_keyframe(root: ET.Element, manifest: Manifest) -> None:
    """The STAND keyframe.

    qpos must cover every joint in document order: the 14 actuated hinges take
    DEFAULT_POSE by name, anything else (the roller rig's four passive wheels)
    starts at zero. Matching by name rather than position is what makes one
    keyframe builder work for both rigs. The 14 servos are torque motors
    driven by `arena.actuator`, so the keyframe holds no command: ctrl is
    zeros.
    """
    slope = _slope_deg(manifest.course)
    spawn = ramp_normal(slope) * SPAWN_HEIGHT_M
    if manifest.course.kind == 'polygon':
        from .vienna_terrain import height_at
        spawn[2]+=height_at(0.,0.)
    free = f"{spawn[0]} {spawn[1]} {spawn[2]} 1 0 0 0"

    pose_by_name = dict(zip(JOINT_NAMES, DEFAULT_POSE))
    worldbody = root.find("worldbody")
    joints = [pose_by_name.get(j.get("name"), 0.0) for j in worldbody.iter("joint")]

    keyframe = _sub(root, "keyframe")
    _sub(
        keyframe,
        "key",
        name=manifest.start.keyframe,
        qpos=free + " " + " ".join(str(v) for v in joints),
        ctrl=" ".join("0.0" for _ in JOINT_NAMES),
    )


def _robot(rig: str, strip_visuals: bool = True) -> tuple[ET.Element, dict[str, bytes]]:
    """A rig's MJCF (optionally stripping visual geoms), and the meshes its geoms use."""
    rig_dir, xml_name = RIG_XML[rig]
    robot_dir = ASSET_ROOT / "robot" / rig_dir
    root = ET.parse(robot_dir / xml_name).getroot()

    if strip_visuals:
        _strip_visuals(root)

    # meshdir is cleared so the assets dict can be keyed by bare filename.
    compiler = root.find("compiler")
    compiler.set("meshdir", "")

    asset = root.find("asset")
    files = [m.get("file") for m in asset.findall("mesh")]
    return root, {f: (robot_dir / "assets" / f).read_bytes() for f in files}


def build_course_xml(manifest: Manifest, *, terrain_scale=1.0, strip_visuals: bool = True) -> tuple[str, dict[str, bytes]]:
    root, assets = _robot(manifest.rig, strip_visuals=strip_visuals)
    _sub(root, "option", timestep=TIMESTEP)
    _inject_course(root, manifest, strip_visuals=strip_visuals)
    _inject_keyframe(root, manifest)
    if manifest.course.kind == 'polygon' and terrain_scale != 1.0:
        from .vienna_city import scale_terrain
        scale_terrain(root,terrain_scale)
    return ET.tostring(root, encoding="unicode"), assets


def _motorized(xml: str, assets: dict[str, bytes]) -> mujoco.MjSpec:
    """The spec of `xml` with the 14 servos as BAM torque motors.

    The vendored MJCF still describes MuJoCo position servos; converting to
    motors here, as training's `bam.mjlab.BamActuator.edit_spec` does, is what
    lets `arena.actuator.Servos` drive them with real torque instead of the
    sandbox's position gain.
    """
    spec = mujoco.MjSpec.from_string(xml, assets=assets)
    for act in spec.actuators:
        act.set_to_motor()
        act.forcelimited = True
        act.forcerange = (-FORCE_LIMIT, FORCE_LIMIT)
        act.ctrllimited = False
        act.gear = [1.0, 0, 0, 0, 0, 0]
    for joint in spec.joints:
        if joint.name in JOINT_NAMES:
            joint.armature = ARMATURE
            joint.damping = np.zeros((3, 1))
            joint.frictionloss = 0.0
            joint.solref_friction = SOLREF_FRICTION
            joint.solimp_friction = SOLIMP_FRICTION
    return spec


def _compiled(spec: mujoco.MjSpec) -> mujoco.MjModel:
    """The model, with training's solver."""
    model = spec.compile()
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.iterations = 10
    model.opt.ls_iterations = 20
    return model


def compile_course(manifest: Manifest) -> mujoco.MjModel:
    """Compile the event's model with the 14 servos as BAM torque motors."""
    return _compiled(_motorized(*build_course_xml(manifest)))


def duck_prefix(k: int) -> str:
    """Duck k's names in a stage's model. Duck 0's are a lone duck's own, so a
    troupe of one is the model a stage always compiled; another duck's carry its
    index."""
    return f"duck{k}/" if k else ""


def _yaw_quat(yaw_deg: float) -> list[float]:
    half = math.radians(yaw_deg) / 2
    return [math.cos(half), 0.0, 0.0, math.sin(half)]


def compile_stage(
    manifest: Manifest,
    layout: Sequence[tuple[str, Start]],
    *,
    terrain_scale=1.0,
    strip_visuals: bool = True,
) -> mujoco.MjModel:
    """A stage's model for a troupe: one robot per duck, `(rig, start)` in duck order.

    Duck 0 is built as `compile_course` builds a lone duck, from the same XML
    with the same names (in its own rig), so a troupe of one compiles to the
    model a stage always played. Every other duck is its rig's own MJCF,
    motorized the same way and grafted onto the world under its prefix
    (`duck_prefix`): each robot keeps its MJCF's own contact rules, and two
    robots' collision geoms collide like any others. The keyframe holds every
    duck at its start, at the stage's spawn height (the roller rig's 2 cm-deep
    spawn included), turned by its yaw; attaching left the new ducks' part of it
    at the origin.
    """
    (rig, _), others = layout[0], layout[1:]
    spec = _motorized(
        *build_course_xml(
            dataclasses.replace(manifest, rig=rig),
            terrain_scale=terrain_scale,
            strip_visuals=strip_visuals,
        )
    )
    for k, (rig, start) in enumerate(others, start=1):
        root, assets = _robot(rig, strip_visuals=strip_visuals)
        robot = _motorized(ET.tostring(root, encoding="unicode"), assets)
        frame = spec.worldbody.add_frame(pos=[start.x, start.y, 0.0], quat=_yaw_quat(start.yaw_deg))
        spec.attach(robot, prefix=duck_prefix(k), frame=frame)
    model = _compiled(spec)
    pose = model.key_qpos[model.key(manifest.start.keyframe).id]
    for k, (_, start) in enumerate(layout):
        prefix = duck_prefix(k)
        trunk = model.body(f"{prefix}trunk_base").id
        free = model.jnt_qposadr[model.body_jntadr[trunk]]
        height = 0.
        if manifest.course.kind == 'polygon':
            from .vienna_terrain import height_at
            height=height_at(start.x,start.y,terrain_scale)
        pose[free : free + 7] = [start.x, start.y, SPAWN_HEIGHT_M+height, *_yaw_quat(start.yaw_deg)]
        for name, angle in zip(JOINT_NAMES, DEFAULT_POSE):
            pose[model.joint(prefix + name).qposadr[0]] = angle
    return model
