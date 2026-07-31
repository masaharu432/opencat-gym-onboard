#!/usr/bin/env python
"""Port bittle-mujoco's measured mass properties into the opencat-gym URDF.

Input:   sim/models/bittle.xml         measured masses (weighed 2026-06-08),
                                       from MarcHesse/bittle-mujoco
         sim/models/bittle_esp32.urdf  the training model, all inertias zero
Output:  sim/models/bittle_esp32_v2inertia.urdf
         a mapping table and a verification report on stdout

Deterministic: re-running it reproduces the output URDF byte for byte.
Only <inertial> elements change; the kinematics are left exactly as they are.

Frame conventions (also printed in the report):
- The MJCF's torso frame puts the shoulder joint plane at z=+0.022, while the
  URDF puts it at z=0, so everything in the torso frame is shifted by
  (0, 0, -0.022). The 2.5 mm (x) and 1.5 mm (y) differences in joint
  PLACEMENT are reported but NOT ported -- the URDF kinematics do not change.
- The MJCF carries no body orientations at all (every frame is parallel to
  the torso). At zero pose its legs point backwards horizontally while the
  URDF's point straight down, so leg-link inertias are rotated about y to
  bring the segment direction onto the link's -z.
- Most MJCF inertial positions are body-local, but the head
  (servo_neck__1) is not: read as local it puts the CoM outside the robot
  (x=114 mm, z=+91 mm), so the mesh-vertex reading (i.e. torso frame) is
  used instead.
- The MJCF shank inertia tensor has its long axis along the joint axis (y),
  which is physically impossible for a shank. It is not used; the shank is
  recomputed from its measured mass as a slender rod (L=50 mm).
"""
from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent      # sim/models
MJCF = HERE / "bittle.xml"
URDF_IN = HERE / "bittle_esp32.urdf"
URDF_OUT = HERE / "bittle_esp32_v2inertia.urdf"

Z_SHOULDER = 0.022          # shoulder joint plane in the MJCF torso frame [m]
URDF_BATTERY_Z = -0.015     # URDF battery joint, z in the torso frame [m]
PAW_MASS = 0.0005           # URDF paw mass, unchanged (split off the shank)
PAW_RADIUS = 0.006
SHANK_LEN = 0.05            # URDF shank segment length [m]


def fvec(s: str) -> np.ndarray:
    return np.array([float(x) for x in s.split()])


def parse_mjcf(path: Path) -> dict:
    """body name -> {pos, ipos, mass, diag}, all left in local notation."""
    out = {}
    for body in ET.parse(path).iter("body"):
        inertial = body.find("inertial")
        if inertial is None:
            continue
        out[body.get("name")] = dict(
            pos=fvec(body.get("pos", "0 0 0")),
            ipos=fvec(inertial.get("pos", "0 0 0")),
            mass=float(inertial.get("mass")),
            diag=fvec(inertial.get("diaginertia")),
        )
    return out


def rot_y(alpha: float) -> np.ndarray:
    c, s = np.cos(alpha), np.sin(alpha)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def seg_to_down(seg: np.ndarray) -> np.ndarray:
    """Rotation about y with R @ seg_dir = (0,0,-1). seg lies in the x-z plane."""
    assert abs(seg[1]) < 0.05 * np.linalg.norm(seg), "segment not in x-z plane"
    alpha = np.arctan2(seg[2], seg[0]) + np.pi / 2   # rotate seg dir onto (0,0,-1)
    R = rot_y(alpha)
    v = R @ (seg / np.linalg.norm(seg))
    assert np.allclose(v, [0, 0, -1], atol=1e-6), v
    return R


def compose(parts) -> tuple[float, np.ndarray, np.ndarray]:
    """[(mass, com(3,), I(3,3) about own com)] -> (M, COM, I about COM)."""
    M = sum(m for m, _, _ in parts)
    COM = sum(m * c for m, c, _ in parts) / M
    I = np.zeros((3, 3))
    for m, c, Ip in parts:
        d = c - COM
        I += Ip + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return M, COM, I


def build_inertials() -> tuple[dict, list[str]]:
    b = parse_mjcf(MJCF)
    notes = []
    zsh = np.array([0, 0, Z_SHOULDER])
    links = {}

    # ---- torso: base + 4 shoulder servos + head (neck servo included) ----
    base = b["torso"]
    head = b["servo_neck__1"]
    parts = [(base["mass"], base["ipos"] - zsh, np.diag(base["diag"]))]
    for name in ("servo_rfs_1", "servo_rrs__1", "servo_lfs_1", "servo_lrs__1"):
        s = b[name]
        assert np.allclose(s["ipos"], 0), name
        parts.append((s["mass"], s["pos"] - zsh, np.diag(s["diag"])))
    # Head: read as mesh-vertex coordinates (i.e. the torso frame). Read as
    # local, the chain origin (0.0476, 0, 0.0359) + ipos lands at
    # x=114 mm / z=+91 mm -- outside the robot's own outline.
    head_com = head["ipos"] - zsh
    notes.append(f"head CoM (vertex reading, URDF torso frame): "
                 f"{np.round(head_com, 4)}")
    parts.append((head["mass"], head_com, np.diag(head["diag"])))
    links["torso"] = compose(parts)

    # ---- battery ---------------------------------------------------------
    bat = b["battery_1"]
    com = bat["pos"] + bat["ipos"] - zsh - np.array([0, 0, URDF_BATTERY_Z])
    links["battery"] = (bat["mass"], com, np.diag(bat["diag"]))
    notes.append(f"battery CoM (URDF torso frame): "
                 f"{np.round(bat['pos'] + bat['ipos'] - zsh, 4)}"
                 f"  (the current URDF has {URDF_BATTERY_Z:+.3f})")

    # ---- upper leg (c_th*): the 6 g bracket just past the shoulder -------
    # Segment direction at the MJCF zero pose = the shoulder-to-knee vector,
    # taken from the rf chain (the sum of the th_rf, tho_rf, c_thorf and
    # servos_rf body positions).
    seg_u = (fvec("0 -0.0023 0") + fvec("-0.013523 0.000445 -0.003623")
             + fvec("-0.03091 -0.004582 -0.008283") + fvec("0 0.007857 0"))
    Ru = seg_to_down(seg_u * np.array([1, 0, 1]))
    notes.append(f"upper segment |seg|={np.linalg.norm(seg_u)*1000:.1f} mm "
                 f"(the URDF has 45.0 mm), rotation "
                 f"{np.degrees(np.arctan2(Ru[0, 2], Ru[0, 0])):.1f} deg")
    # The hind legs (c_thrr/c_thlr) carry the opposite sign on inertial x
    # (+0.02), yet their child-body layout is identical to the front legs'
    # (both point along -x) -- so this is a convention inconsistency, not a
    # real difference. The front-leg local value is used for all four legs
    # (symmetric, and y=0 so no mirroring is needed).
    c_front = b["c_thrf__1"]
    assert np.allclose(np.abs(b["c_thrr_1"]["ipos"]), np.abs(c_front["ipos"]))
    com_u = Ru @ c_front["ipos"]
    I_u = Ru @ np.diag(c_front["diag"]) @ Ru.T
    for urdf_name in ("left_upper_arm", "right_upper_arm",
                      "left_upper_leg", "right_upper_leg"):
        links[urdf_name] = (c_front["mass"], com_u, I_u)
    notes.append(f"upper CoM (URDF link frame): {np.round(com_u, 4)} "
                 "(the hind-leg MJCF values are convention-inconsistent, so "
                 "the front-leg value is used for all four legs)")

    # ---- lower leg (knee servo + shank rod - paw) ------------------------
    # Knee-to-foot direction: the foot site inside servos_rf, checked by
    # forward kinematics to sit at z=0 in the stand pose.
    seg_k = fvec("0.01869 0 -0.02242")
    Rk = seg_to_down(seg_k)
    notes.append(f"knee->foot rotation "
                 f"{np.degrees(np.arctan2(Rk[0, 2], Rk[0, 0])):.1f} deg "
                 f"(the MJCF zero pose has the knee already bent)")
    # The knee servos have the same problem: the hind legs (servos_rr/lr)
    # sit +0.054 off the front legs on inertial x, another convention
    # inconsistency. The front rf local value is used as the reference (its
    # CoM sits near the knee joint, about (-4, +20, -5) mm) and only y (the
    # lateral direction; on a right leg +0.02 means inboard) is mirrored.
    sv_ref = b["servos_rf_1"]
    m_rod = b["shank_rf_1"]["mass"] - PAW_MASS
    I_perp = m_rod * SHANK_LEN ** 2 / 12
    for urdf_name, y_sign in (("left_lower_arm", -1), ("right_lower_arm", 1),
                              ("left_lower_leg", -1), ("right_lower_leg", 1)):
        ipos = sv_ref["ipos"] * np.array([1, y_sign, 1])
        com_sv = Rk @ (ipos * np.array([1, 0, 1]))     # rotate x and z
        com_sv[1] = ipos[1]                            # y (joint axis) unchanged
        I_sv = Rk @ np.diag(sv_ref["diag"]) @ Rk.T
        # shank: measured 3.3 g less the 0.5 g paw, recomputed as an L=50mm rod
        rod = (m_rod, np.array([0, 0, -SHANK_LEN / 2]),
               np.diag([I_perp, I_perp, 1e-8]))
        m, com, I = compose([(sv_ref["mass"], com_sv, I_sv), rod])
        links[urdf_name] = (m, com, I)
    notes.append(f"shank rod approximation: {m_rod*1000:.1f} g, "
                 f"L={SHANK_LEN*1000:.0f} mm (the MJCF shank tensor has its "
                 "long axis along the joint axis, which is inconsistent, so "
                 "it is not used)")

    # ---- paw: unchanged at 0.5 g, sphere r=6 mm --------------------------
    I_paw = 2 / 5 * PAW_MASS * PAW_RADIUS ** 2
    for name in ("left_front_paw", "right_front_paw",
                 "left_back_paw", "right_back_paw"):
        links[name] = (PAW_MASS, np.zeros(3), np.eye(3) * I_paw)

    return links, notes


def write_urdf(links: dict) -> None:
    tree = ET.parse(URDF_IN)
    for link in tree.getroot().iter("link"):
        name = link.get("name")
        if name not in links:
            raise KeyError(f"URDF link {name} has no ported inertial")
        m, com, I = links[name]
        inertial = link.find("inertial")
        inertial.clear()
        ET.SubElement(inertial, "origin",
                      xyz=" ".join(f"{v:.6g}" for v in com), rpy="0 0 0")
        ET.SubElement(inertial, "mass", value=f"{m:.6g}")
        ET.SubElement(inertial, "inertia",
                      ixx=f"{I[0,0]:.6g}", iyy=f"{I[1,1]:.6g}", izz=f"{I[2,2]:.6g}",
                      ixy=f"{I[0,1]:.6g}", ixz=f"{I[0,2]:.6g}", iyz=f"{I[1,2]:.6g}")
    header = ("<!-- GENERATED by sim/models/port_inertia.py - DO NOT EDIT.\n"
              "     Mass properties ported from bittle-mujoco (measured 2026-06-08,\n"
              "     Bittle X V1). Kinematics identical to bittle_esp32.urdf.\n"
              "     Load with URDF_USE_INERTIA_FROM_FILE or the values are ignored. -->\n")
    txt = ET.tostring(tree.getroot(), encoding="unicode")
    URDF_OUT.write_text('<?xml version="1.0"?>\n' + header + txt + "\n")


def report(links: dict, notes: list[str]) -> None:
    print("=== mapping result (per URDF link) ===")
    print(f"{'link':18s} {'mass[g]':>8s}  {'CoM [mm]':>24s}  diag(I) [kg m^2]")
    total = 0.0
    for name, (m, com, I) in links.items():
        total += m
        print(f"{name:18s} {m*1000:8.1f}  "
              f"[{com[0]*1000:6.1f} {com[1]*1000:6.1f} {com[2]*1000:6.1f}]  "
              f"({I[0,0]:.2e} {I[1,1]:.2e} {I[2,2]:.2e})")
    print(f"{'TOTAL':18s} {total*1000:8.1f}   (weighed 273.5 g)")
    assert abs(total - 0.2735) < 1e-4, total
    print("\n=== conventions and notes ===")
    for n in notes:
        print(f"- {n}")


def verify() -> None:
    import pybullet as p
    import pybullet_data
    start_deg = np.array([1, 0, 1, 0, 1, 0, 1, 0]) * 50

    for label, path, flags_extra in (
            ("OLD", URDF_IN, 0), ("NEW", URDF_OUT, p.URDF_USE_INERTIA_FROM_FILE)):
        cid = p.connect(p.DIRECT)
        p.setTimeStep(1 / 240)
        p.setGravity(0, 0, -9.81)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.loadURDF("plane.urdf")
        rid = p.loadURDF(str(path), [0, 0, 0.08], [0, 0, 0, 1],
                         flags=p.URDF_USE_SELF_COLLISION | flags_extra)
        joints = [j for j in range(p.getNumJoints(rid))
                  if p.getJointInfo(rid, j)[2] == p.JOINT_REVOLUTE]
        print(f"\n=== {label}: {path.name} ===")
        print(f"{'link':18s} {'mass[g]':>8s}  {'inertia diag':>30s}  local CoM [mm]")
        total = 0.0
        for li in [-1] + list(range(p.getNumJoints(rid))):
            di = p.getDynamicsInfo(rid, li)
            name = (p.getBodyInfo(rid)[1].decode() if li == -1
                    else p.getJointInfo(rid, li)[12].decode())
            total += di[0]
            print(f"{name:18s} {di[0]*1000:8.2f}  "
                  f"({di[2][0]:.2e} {di[2][1]:.2e} {di[2][2]:.2e})  "
                  f"[{di[3][0]*1000:5.1f} {di[3][1]*1000:5.1f} {di[3][2]*1000:5.1f}]")
        print(f"{'TOTAL':18s} {total*1000:8.2f}")

        for j, ang in zip(joints, np.deg2rad(start_deg)):
            p.resetJointState(rid, j, ang)
        # stand test: hold START_POSE for 3 s (force 0.2, same as the env)
        max_rp = np.zeros(2)
        for i in range(720):
            p.setJointMotorControlArray(
                rid, joints, p.POSITION_CONTROL,
                targetPositions=np.deg2rad(start_deg), forces=[0.2] * 8)
            p.stepSimulation()
            _, orn = p.getBasePositionAndOrientation(rid)
            rp = np.abs(p.getEulerFromQuaternion(orn)[:2])
            max_rp = np.maximum(max_rp, rp)
        pos, orn = p.getBasePositionAndOrientation(rid)
        rpy = np.degrees(p.getEulerFromQuaternion(orn))
        # whole-body CoM
        ms = [p.getDynamicsInfo(rid, -1)[0]] + \
             [p.getDynamicsInfo(rid, li)[0] for li in range(p.getNumJoints(rid))]
        cs = [pos] + [p.getLinkState(rid, li)[0]
                      for li in range(p.getNumJoints(rid))]
        com = sum(m * np.array(c) for m, c in zip(ms, cs)) / sum(ms)
        print(f"stand 3s: base z={pos[2]*1000:.1f} mm  rpy=({rpy[0]:.1f}, {rpy[1]:.1f}, "
              f"{rpy[2]:.1f}) deg  max|roll|={np.degrees(max_rp[0]):.1f} "
              f"max|pitch|={np.degrees(max_rp[1]):.1f}")
        print(f"whole-body CoM: [{com[0]*1000:6.1f} {com[1]*1000:6.1f} "
              f"{com[2]*1000:6.1f}] mm")
        p.disconnect(cid)


def main() -> int:
    links, notes = build_inertials()
    report(links, notes)
    write_urdf(links)
    print(f"\nwrote {URDF_OUT}")
    verify()
    return 0


if __name__ == "__main__":
    sys.exit(main())
