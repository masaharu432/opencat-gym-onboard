#!/usr/bin/env python
"""bittle-mujoco 実測質量特性を opencat-gym URDF へ移植する。

入力:  sim/models/bittle.xml  (実測質量, 2026-06-08 計量, MarcHesse/bittle-mujoco 由来)
       sim/models/bittle_esp32.urdf  (現行学習モデル, 慣性ゼロ)
出力:  sim/models/bittle_esp32_v2inertia.urdf
       stdout にマッピング表・検証レポート

座標系の取り決め(レポートにも出力):
- MJCF torso 座標系の肩関節面は z=+0.022。URDF は肩関節が z=0 なので
  torso 系の移植は一律 (0,0,-0.022) 平行移動。x の 2.5 mm / y の 1.5 mm の
  関節配置差は移植せず報告のみ(URDF の運動学は変えない)。
- MJCF はボディ姿勢回転を一切持たない(全フレームが torso と平行)。ゼロ姿勢で
  MJCF の脚は後方水平、URDF の脚は鉛直下向きなので、脚リンクの慣性は
  「セグメント方向 → -z」の y 軸回転で URDF リンク系へ回す。
- MJCF の inertial pos は大半がボディローカルだが、頭部 (servo_neck__1) だけは
  ローカル解釈だと CoM がロボット外 (x=114mm, z=+91mm) に出るため、
  メッシュ頂点座標(=torso系)解釈を採用する。判断根拠はレポート参照。
- MJCF shank の慣性テンソルは長軸が関節軸(y)方向になっており物理的に不整合
  なので採用せず、実測質量から細長棒(L=50mm)として計算し直す。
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

Z_SHOULDER = 0.022          # MJCF torso 系での肩関節面高さ [m]
URDF_BATTERY_Z = -0.015     # URDF battery joint の torso 系 z [m]
PAW_MASS = 0.0005           # URDF paw 質量は据え置き(下腿から分離)
PAW_RADIUS = 0.006
SHANK_LEN = 0.05            # URDF 下腿セグメント長 [m]


def fvec(s: str) -> np.ndarray:
    return np.array([float(x) for x in s.split()])


def parse_mjcf(path: Path) -> dict:
    """body name -> {pos, ipos, mass, diag}(いずれもローカル表記のまま)"""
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
    """y軸回転 R で R@seg_dir = (0,0,-1) になる R を返す(seg は x-z 面内)。"""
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

    # ---- torso: base + 肩サーボ4 + 頭部(首サーボ込み) --------------------
    base = b["torso"]
    head = b["servo_neck__1"]
    parts = [(base["mass"], base["ipos"] - zsh, np.diag(base["diag"]))]
    for name in ("servo_rfs_1", "servo_rrs__1", "servo_lfs_1", "servo_lrs__1"):
        s = b[name]
        assert np.allclose(s["ipos"], 0), name
        parts.append((s["mass"], s["pos"] - zsh, np.diag(s["diag"])))
    # 頭部: 頂点座標(=torso系)解釈。ローカル解釈だと chain 原点(0.0476,0,0.0359)
    # + ipos で x=114mm/z=+91mm となりロボット外形の外に出る。
    head_com = head["ipos"] - zsh
    notes.append(f"head CoM (vertex解釈, URDF torso系): {np.round(head_com, 4)}")
    parts.append((head["mass"], head_com, np.diag(head["diag"])))
    links["torso"] = compose(parts)

    # ---- battery ---------------------------------------------------------
    bat = b["battery_1"]
    com = bat["pos"] + bat["ipos"] - zsh - np.array([0, 0, URDF_BATTERY_Z])
    links["battery"] = (bat["mass"], com, np.diag(bat["diag"]))
    notes.append(f"battery CoM (URDF torso系): {np.round(bat['pos'] + bat['ipos'] - zsh, 4)}"
                 f"  (現行 URDF は {URDF_BATTERY_Z:+.3f})")

    # ---- 上腿 (c_th*): 肩関節直後のブラケット 6 g ------------------------
    # MJCF ゼロ姿勢のセグメント方向 = 肩関節→膝関節ベクトル。rf の chain
    # (th_rf + tho_rf + c_thorf + servos_rf の body pos 和)から取る。
    seg_u = (fvec("0 -0.0023 0") + fvec("-0.013523 0.000445 -0.003623")
             + fvec("-0.03091 -0.004582 -0.008283") + fvec("0 0.007857 0"))
    Ru = seg_to_down(seg_u * np.array([1, 0, 1]))
    notes.append(f"upper segment |seg|={np.linalg.norm(seg_u)*1000:.1f} mm "
                 f"(URDF は 45.0 mm), 回転角 {np.degrees(np.arctan2(Ru[0, 2], Ru[0, 0])):.1f} deg")
    # 後脚 (c_thrr/c_thlr) の inertial x は前脚と符号が逆(+0.02)だが、chain の
    # 子ボディ配置は前後で同一(どちらも -x 方向)なので座標規約の不整合と判断。
    # 前脚のローカル値を全脚共通で使う(左右対称、y=0 なので鏡映も不要)。
    c_front = b["c_thrf__1"]
    assert np.allclose(np.abs(b["c_thrr_1"]["ipos"]), np.abs(c_front["ipos"]))
    com_u = Ru @ c_front["ipos"]
    I_u = Ru @ np.diag(c_front["diag"]) @ Ru.T
    for urdf_name in ("left_upper_arm", "right_upper_arm",
                      "left_upper_leg", "right_upper_leg"):
        links[urdf_name] = (c_front["mass"], com_u, I_u)
    notes.append(f"upper CoM (URDF リンク系): {np.round(com_u, 4)} "
                 "(後脚 MJCF 値は規約不整合のため前脚値を全脚に使用)")

    # ---- 下腿 (膝サーボ + shank 棒 - paw) --------------------------------
    # 膝関節→足先方向: foot site (servos_rf 内, FK検証済み z=0@stand)を使用
    seg_k = fvec("0.01869 0 -0.02242")
    Rk = seg_to_down(seg_k)
    notes.append(f"knee->foot rotation {np.degrees(np.arctan2(Rk[0, 2], Rk[0, 0])):.1f} deg "
                 f"(MJCFゼロ姿勢は膝が曲がった状態のため)")
    # 膝サーボも後脚 (servos_rr/lr) の inertial x が前脚と +0.054 ずれており
    # 規約不整合。前脚 rf のローカル値 (CoM が膝関節近傍 ≈ (-4, +20, -5) mm) を
    # 基準にし、y (体側方向: 右脚 +0.02 = 内側) のみ左右で鏡映する。
    sv_ref = b["servos_rf_1"]
    m_rod = b["shank_rf_1"]["mass"] - PAW_MASS
    I_perp = m_rod * SHANK_LEN ** 2 / 12
    for urdf_name, y_sign in (("left_lower_arm", -1), ("right_lower_arm", 1),
                              ("left_lower_leg", -1), ("right_lower_leg", 1)):
        ipos = sv_ref["ipos"] * np.array([1, y_sign, 1])
        com_sv = Rk @ (ipos * np.array([1, 0, 1]))     # x,z を回転
        com_sv[1] = ipos[1]                            # y(関節軸)は不変
        I_sv = Rk @ np.diag(sv_ref["diag"]) @ Rk.T
        # shank: 実測 3.3 g から paw 0.5 g を除き、L=50mm の棒として再計算
        rod = (m_rod, np.array([0, 0, -SHANK_LEN / 2]),
               np.diag([I_perp, I_perp, 1e-8]))
        m, com, I = compose([(sv_ref["mass"], com_sv, I_sv), rod])
        links[urdf_name] = (m, com, I)
    notes.append(f"shank 棒近似: {m_rod*1000:.1f} g, L={SHANK_LEN*1000:.0f} mm "
                 "(MJCF の shank テンソルは長軸が関節軸向きで不整合のため不採用)")

    # ---- paw: 据え置き 0.5 g, 球 r=6mm -----------------------------------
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
    header = ("<!-- GENERATED by training/tools/port_inertia.py - DO NOT EDIT.\n"
              "     Mass properties ported from bittle-mujoco (measured 2026-06-08,\n"
              "     Bittle X V1). Kinematics identical to bittle_esp32.urdf.\n"
              "     Load with URDF_USE_INERTIA_FROM_FILE or the values are ignored. -->\n")
    txt = ET.tostring(tree.getroot(), encoding="unicode")
    URDF_OUT.write_text('<?xml version="1.0"?>\n' + header + txt + "\n")


def report(links: dict, notes: list[str]) -> None:
    print("=== マッピング結果 (URDF リンク別) ===")
    print(f"{'link':18s} {'mass[g]':>8s}  {'CoM [mm]':>24s}  diag(I) [kg m^2]")
    total = 0.0
    for name, (m, com, I) in links.items():
        total += m
        print(f"{name:18s} {m*1000:8.1f}  "
              f"[{com[0]*1000:6.1f} {com[1]*1000:6.1f} {com[2]*1000:6.1f}]  "
              f"({I[0,0]:.2e} {I[1,1]:.2e} {I[2,2]:.2e})")
    print(f"{'TOTAL':18s} {total*1000:8.1f}   (実測 273.5 g)")
    assert abs(total - 0.2735) < 1e-4, total
    print("\n=== 取り決め・注記 ===")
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
        # stand test: 3 s, START_POSE を保持 (env と同じ force 0.2)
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
        # 全身 CoM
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
