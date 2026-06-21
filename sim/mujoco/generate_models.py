#!/usr/bin/env python3
"""
Generate 4 MuJoCo MJCF XML robot arm models for the flexible-arm embodied AI project.
All models use primitive geoms only, are self-contained (no external meshes),
and include proper compiler, option, asset, worldbody, actuator, and sensor sections.
"""
import os

BASE = os.path.dirname(os.path.abspath(__file__))

XML_HDR = '<?xml version="1.0" encoding="UTF-8"?>\n'
OPEN = '<mujoco model="{name}">\n'
CLOSE = '</mujoco>\n'


def L(indent, text):
    """Return an indented line."""
    return '  ' * indent + text


def write_file(filename, content):
    path = os.path.join(BASE, filename)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"  Written: {path}")


def gen_arm_lines(pfx, base_indent, mirror=False):
    """
    Generate complete 7-DOF arm + gripper as list of indented XML lines.
    Handles all opening AND closing tags properly.
    """
    I = base_indent
    o = []  # output lines
    yaw_rng = "1.57 3.14" if not mirror else "-3.14 -1.57"

    def a(depth, text):
        o.append(L(depth, text))

    a(I,   f'<body name="{pfx}arm_mount" pos="0 0 0">')
    a(I+1, f'<geom name="{pfx}mount_geom" type="cylinder" size="0.04 0.025" rgba="0.45 0.45 0.45 1" mass="0.5"/>')
    a(I+1, f'<body name="{pfx}shoulder" pos="0 0 0.03">')
    a(I+2, f'<joint name="{pfx}shoulder_yaw" type="hinge" axis="0 0 1" range="{yaw_rng}" damping="5"/>')
    a(I+2, f'<geom name="{pfx}shoulder_geom" type="sphere" size="0.035" rgba="0.2 0.2 0.7 1" mass="0.3"/>')
    a(I+2, f'<body name="{pfx}upper_arm" pos="0 0 0">')
    a(I+3, f'<joint name="{pfx}shoulder_pitch" type="hinge" axis="0 1 0" range="-1.57 1.57" damping="5"/>')
    a(I+3, f'<geom name="{pfx}upper_arm_geom" type="cylinder" fromto="0 0 0 0 0 -0.3" size="0.03" rgba="0.3 0.3 0.8 1" mass="0.8"/>')
    a(I+3, f'<body name="{pfx}ua_roll" pos="0 0 0">')
    a(I+4, f'<joint name="{pfx}shoulder_roll" type="hinge" axis="0 0 1" range="-1.57 1.57" damping="3"/>')
    a(I+4, f'<body name="{pfx}elbow_body" pos="0 0 -0.3">')
    a(I+5, f'<joint name="{pfx}elbow_pitch" type="hinge" axis="0 1 0" range="-2.3 0" damping="3"/>')
    a(I+5, f'<geom name="{pfx}elbow_geom" type="sphere" size="0.028" rgba="0.5 0.5 0.5 1" mass="0.15"/>')
    a(I+5, f'<geom name="{pfx}forearm_geom" type="cylinder" fromto="0 0 0 0 0 -0.25" size="0.025" rgba="0.35 0.35 0.75 1" mass="0.6"/>')
    a(I+5, f'<body name="{pfx}wrist_yaw_body" pos="0 0 -0.25">')
    a(I+6, f'<joint name="{pfx}wrist_yaw" type="hinge" axis="0 0 1" range="-1.57 1.57" damping="1"/>')
    a(I+6, f'<geom name="{pfx}wrist_geom" type="sphere" size="0.022" rgba="0.5 0.5 0.5 1" mass="0.08"/>')
    a(I+6, f'<body name="{pfx}wrist_pitch_body" pos="0 0 0">')
    a(I+7, f'<joint name="{pfx}wrist_pitch" type="hinge" axis="0 1 0" range="-1.0 1.0" damping="1"/>')
    a(I+7, f'<body name="{pfx}wrist_roll_body" pos="0 0 0">')
    a(I+8, f'<joint name="{pfx}wrist_roll" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="0.5"/>')
    a(I+8, f'<body name="{pfx}palm" pos="0 0 -0.03">')
    a(I+9, f'<geom name="{pfx}palm_geom" type="box" size="0.03 0.02 0.015" rgba="0.2 0.6 0.2 1" mass="0.15"/>')
    a(I+9, f'<camera name="{pfx}wrist_cam" pos="0.04 0 0.01" xyaxes="0 -1 0 0 0 1" fovy="90"/>')
    # Left finger
    a(I+9, f'<body name="{pfx}l_finger" pos="0 0.02 -0.02">')
    a(I+10, f'<joint name="{pfx}l_finger_joint" type="hinge" axis="0 0 1" range="0 0.04" damping="0.5"/>')
    a(I+10, f'<geom name="{pfx}l_finger_geom" type="box" size="0.006 0.004 0.025" rgba="0.15 0.5 0.15 1" mass="0.02" friction="1 0.01 0.001"/>')
    a(I+10, f'<geom name="{pfx}l_fingertip" type="sphere" size="0.006" pos="0 0 -0.025" rgba="0.9 0.9 0.1 1" mass="0.005"/>')
    a(I+10, f'<site name="{pfx}l_fingertip_site" pos="0 0 -0.025" size="0.003" rgba="1 1 0 0"/>')
    a(I+9, '</body>')
    # Right finger
    a(I+9, f'<body name="{pfx}r_finger" pos="0 -0.02 -0.02">')
    a(I+10, f'<joint name="{pfx}r_finger_joint" type="hinge" axis="0 0 -1" range="0 0.04" damping="0.5"/>')
    a(I+10, f'<geom name="{pfx}r_finger_geom" type="box" size="0.006 0.004 0.025" rgba="0.15 0.5 0.15 1" mass="0.02" friction="1 0.01 0.001"/>')
    a(I+10, f'<geom name="{pfx}r_fingertip" type="sphere" size="0.006" pos="0 0 -0.025" rgba="0.9 0.9 0.1 1" mass="0.005"/>')
    a(I+10, f'<site name="{pfx}r_fingertip_site" pos="0 0 -0.025" size="0.003" rgba="1 1 0 0"/>')
    a(I+9, '</body>')
    # Close: palm, wrist_roll_body, wrist_pitch_body, wrist_yaw_body, elbow_body, ua_roll, upper_arm, shoulder, arm_mount
    a(I+8, '</body>')  # palm
    a(I+7, '</body>')  # wrist_roll_body
    a(I+6, '</body>')  # wrist_pitch_body
    a(I+5, '</body>')  # wrist_yaw_body
    a(I+4, '</body>')  # elbow_body
    a(I+3, '</body>')  # ua_roll
    a(I+2, '</body>')  # upper_arm
    a(I+1, '</body>')  # shoulder
    a(I,   '</body>')  # arm_mount

    return o


def actuators_7dof(pfx, gain_scale=1.0):
    """Return actuator XML lines for a 7-DOF arm + 2-DOF gripper."""
    gs = gain_scale
    lines = []
    joints = [
        (f"{pfx}shoulder_yaw",  100*gs, 20, "-3.14 3.14"),
        (f"{pfx}shoulder_pitch", 100*gs, 20, "-1.57 1.57"),
        (f"{pfx}shoulder_roll",   60*gs, 10, "-1.57 1.57"),
        (f"{pfx}elbow_pitch",     80*gs, 15, "-2.3 0"),
        (f"{pfx}wrist_yaw",       30*gs,  5, "-1.57 1.57"),
        (f"{pfx}wrist_pitch",     30*gs,  5, "-1.0 1.0"),
        (f"{pfx}wrist_roll",      20*gs,  3, "-3.14 3.14"),
        (f"{pfx}l_finger_joint",  20,     5, "0 0.04"),
        (f"{pfx}r_finger_joint",  20,     5, "0 0.04"),
    ]
    for name, kp, kv, cr in joints:
        lines.append(f'    <position name="{name}_act" joint="{name}" kp="{kp}" kv="{kv}" ctrlrange="{cr}"/>')
    return lines


def sensors_7dof(pfx, ee_body):
    """Return sensor XML lines for a 7-DOF arm."""
    joints = [
        f"{pfx}shoulder_yaw", f"{pfx}shoulder_pitch", f"{pfx}shoulder_roll",
        f"{pfx}elbow_pitch", f"{pfx}wrist_yaw", f"{pfx}wrist_pitch", f"{pfx}wrist_roll",
        f"{pfx}l_finger_joint", f"{pfx}r_finger_joint",
    ]
    lines = []
    for j in joints:
        lines.append(f'    <jointpos name="{j}_pos" joint="{j}"/>')
    for j in joints:
        lines.append(f'    <jointvel name="{j}_vel" joint="{j}"/>')
    lines.append(f'    <framepos name="{pfx}ee_pos" objtype="body" objname="{ee_body}"/>')
    lines.append(f'    <framequat name="{pfx}ee_quat" objtype="body" objname="{ee_body}"/>')
    lines.append(f'    <force name="{pfx}l_finger_force" site="{pfx}l_fingertip_site"/>')
    lines.append(f'    <force name="{pfx}r_finger_force" site="{pfx}r_fingertip_site"/>')
    return lines


# ============================================================================
# FILE 1: Hyper-Redundant Arm (20-DOF snake/tentacle)
# ============================================================================
def generate_hyper_redundant():
    N = 20
    seg_len = 0.03
    seg_r = 0.02
    parts = []
    p = parts.append

    p(XML_HDR)
    p(OPEN.format(name="hyper_redundant_arm"))

    # Compiler
    p('  <compiler angle="radian" autolimits="true" integrator="RK4" timestep="0.001"/>\n')

    # Option
    p('  <option timestep="0.002" gravity="0 0 -9.81" iterations="50" solver="Newton">\n')
    p('    <flag contact="enable" energy="enable"/>\n')
    p('  </option>\n')

    # Default
    p('  <default>\n')
    p('    <joint damping="0.5" armature="0.001"/>\n')
    p('    <geom contype="1" conaffinity="1" friction="0.8 0.02 0.01"/>\n')
    p('  </default>\n')

    # Asset
    p('  <asset>\n')
    p('    <texture type="skybox" builtin="gradient" rgb1="0.4 0.5 0.7" rgb2="0.1 0.1 0.2" width="512" height="512"/>')
    p('    <texture name="floor_tex" type="2d" builtin="checker" rgb1="0.25 0.25 0.25" rgb2="0.35 0.35 0.35" width="512" height="512"/>')
    p('    <material name="floor_mat" texture="floor_tex" texrepeat="8 8" specular="0.1" shininess="0.1"/>')
    p('    <material name="table_mat" rgba="0.55 0.35 0.15 1" specular="0.3" shininess="0.3"/>')
    p('    <material name="target_mat" rgba="0.85 0.1 0.1 1" specular="0.5" shininess="0.5"/>')
    p('  </asset>\n')

    # Worldbody
    p('  <worldbody>')
    p('    <light pos="0 0 2.5" dir="0 0 -1" diffuse="0.7 0.7 0.7" specular="0.3 0.3 0.3"/>')
    p('    <geom name="floor" type="plane" size="2 2 0.1" material="floor_mat"/>')

    # Table
    p('    <body name="table" pos="0.3 0 0.35">')
    p('      <geom name="table_top" type="box" size="0.35 0.3 0.02" material="table_mat" mass="5"/>')
    p('      <geom name="table_leg1" type="cylinder" pos="0.3 0.25 -0.175" size="0.02 0.175" rgba="0.4 0.25 0.1 1"/>')
    p('      <geom name="table_leg2" type="cylinder" pos="-0.3 0.25 -0.175" size="0.02 0.175" rgba="0.4 0.25 0.1 1"/>')
    p('      <geom name="table_leg3" type="cylinder" pos="0.3 -0.25 -0.175" size="0.02 0.175" rgba="0.4 0.25 0.1 1"/>')
    p('      <geom name="table_leg4" type="cylinder" pos="-0.3 -0.25 -0.175" size="0.02 0.175" rgba="0.4 0.25 0.1 1"/>')
    p('    </body>')

    # Target object
    p('    <body name="target_cube" pos="0.4 0 0.40">')
    p('      <freejoint name="target_freejoint"/>')
    p('      <geom name="target_geom" type="box" size="0.02 0.02 0.02" material="target_mat" mass="0.05"/>')
    p('      <site name="target_site" size="0.001" rgba="1 0 0 0"/>')
    p('    </body>')

    # Overhead camera
    p('    <camera name="overhead_cam" pos="0.3 0.4 1.2" xyaxes="1 0 0 0 -1 0" fovy="60"/>')

    # Arm base on table
    p('    <body name="arm_base" pos="0.05 0 0.39">')
    p('      <geom name="base_geom" type="cylinder" size="0.03 0.015" rgba="0.3 0.3 0.3 1" mass="0.5"/>')

    # 20 nested segments
    for i in range(N):
        indent = 6 + i
        pad = '  ' * indent
        p(f'{pad}<body name="seg{i}" pos="0 0 {seg_len}">')
        p(f'{pad}  <joint name="seg{i}_pitch" type="hinge" axis="0 1 0" range="-0.3 0.3" damping="{0.3 + i*0.01:.2f}"/>')
        p(f'{pad}  <joint name="seg{i}_yaw" type="hinge" axis="0 0 1" range="-0.3 0.3" damping="{0.3 + i*0.01:.2f}"/>')
        p(f'{pad}  <geom name="seg{i}_geom" type="cylinder" size="{seg_r} {seg_len/2:.4f}" rgba="0.2 0.55 0.75 1" mass="0.02"/>')
        p(f'{pad}  <site name="seg{i}_site" size="0.003" rgba="0 1 0 0.4"/>')

    # End-effector (deepest level)
    d = 6 + N
    pad = '  ' * d
    p(f'{pad}<body name="end_effector" pos="0 0 {seg_len}">')
    p(f'{pad}  <geom name="ee_geom" type="sphere" size="0.015" rgba="1 0.5 0 1" mass="0.02"/>')
    p(f'{pad}  <site name="ee_site" size="0.016" rgba="1 0.5 0 0.3"/>')
    p(f'{pad}  <site name="ee_touch_site" type="sphere" size="0.018" rgba="1 1 0 0.2"/>')
    p(f'{pad}  <camera name="wrist_cam" pos="0.03 0 0.01" xyaxes="0 -1 0 0 0 1" fovy="90"/>')
    p(f'{pad}</body>')

    # Close all segment bodies
    for i in range(N - 1, -1, -1):
        pad = '  ' * (6 + i)
        p(f'{pad}</body>')

    p('    </body>')  # arm_base
    p('  </worldbody>\n')

    # Contact
    p('  <contact>')
    p('    <pair geom1="ee_geom" geom2="target_geom" friction="0.8 0.8 0.01 0.01 0.01" solimp="0.9 0.95 0.01"/>')
    p('    <pair geom1="ee_geom" geom2="table_top" friction="0.5 0.5 0.01 0.01 0.01"/>')
    p('  </contact>\n')

    # Actuator: position actuators for all 40 joints
    p('  <actuator>')
    for i in range(N):
        kp = max(3, 10 - i * 0.25)
        kv = max(0.3, 2 - i * 0.07)
        p(f'    <position name="seg{i}_pitch_act" joint="seg{i}_pitch" kp="{kp:.1f}" kv="{kv:.2f}" ctrlrange="-0.3 0.3"/>')
        p(f'    <position name="seg{i}_yaw_act" joint="seg{i}_yaw" kp="{kp:.1f}" kv="{kv:.2f}" ctrlrange="-0.3 0.3"/>')
    p('  </actuator>\n')

    # Sensor
    p('  <sensor>')
    for i in range(N):
        p(f'    <jointpos name="seg{i}_pitch_s" joint="seg{i}_pitch"/>')
        p(f'    <jointpos name="seg{i}_yaw_s" joint="seg{i}_yaw"/>')
    for i in range(N):
        p(f'    <jointvel name="seg{i}_pitch_v" joint="seg{i}_pitch"/>')
        p(f'    <jointvel name="seg{i}_yaw_v" joint="seg{i}_yaw"/>')
    p('    <framepos name="ee_position" objtype="body" objname="end_effector"/>')
    p('    <framequat name="ee_orientation" objtype="body" objname="end_effector"/>')
    p('    <framelinvel name="ee_linvel" objtype="body" objname="end_effector"/>')
    p('    <touch name="ee_touch" site="ee_touch_site"/>')
    p('    <accelerometer name="ee_accel" site="ee_site"/>')
    p('  </sensor>\n')

    p(CLOSE)
    write_file('hyper_redundant_arm.xml', '\n'.join(parts))


# ============================================================================
# FILE 2: Anthropomorphic Arm (7-DOF + gripper)
# ============================================================================
def generate_anthropomorphic():
    parts = []
    p = parts.append

    p(XML_HDR)
    p(OPEN.format(name="anthropomorphic_arm"))

    p('  <compiler angle="radian" autolimits="true" integrator="RK4" timestep="0.001"/>\n')

    p('  <option timestep="0.002" gravity="0 0 -9.81" iterations="50" solver="Newton">\n')
    p('    <flag contact="enable" energy="enable"/>\n')
    p('  </option>\n')

    p('  <default>\n')
    p('    <joint armature="0.005"/>\n')
    p('    <geom contype="1" conaffinity="1" friction="0.6 0.02 0.01"/>\n')
    p('  </default>\n')

    p('  <asset>\n')
    p('    <texture type="skybox" builtin="gradient" rgb1="0.35 0.45 0.65" rgb2="0.08 0.08 0.15" width="512" height="512"/>')
    p('    <texture name="floor_tex" type="2d" builtin="checker" rgb1="0.2 0.22 0.25" rgb2="0.3 0.32 0.35" width="512" height="512"/>')
    p('    <material name="floor_mat" texture="floor_tex" texrepeat="8 8" specular="0.1"/>')
    p('    <material name="table_mat" rgba="0.5 0.32 0.12 1" specular="0.3"/>')
    p('    <material name="red_mat" rgba="0.85 0.1 0.1 1" specular="0.5"/>')
    p('    <material name="green_mat" rgba="0.1 0.85 0.1 1" specular="0.5"/>')
    p('    <material name="blue_mat" rgba="0.1 0.1 0.85 1" specular="0.5"/>')
    p('  </asset>\n')

    p('  <worldbody>')
    p('    <light pos="0 0 2.5" dir="0 0 -1" diffuse="0.7 0.7 0.7" specular="0.3 0.3 0.3"/>')
    p('    <geom name="floor" type="plane" size="2 2 0.1" material="floor_mat"/>')

    # Table
    p('    <body name="table" pos="0.3 0 0.35">')
    p('      <geom name="table_top" type="box" size="0.4 0.35 0.02" material="table_mat" mass="8"/>')
    p('      <geom name="tleg1" type="cylinder" pos="0.35 0.3 -0.175" size="0.02 0.175" rgba="0.4 0.25 0.1 1"/>')
    p('      <geom name="tleg2" type="cylinder" pos="-0.35 0.3 -0.175" size="0.02 0.175" rgba="0.4 0.25 0.1 1"/>')
    p('      <geom name="tleg3" type="cylinder" pos="0.35 -0.3 -0.175" size="0.02 0.175" rgba="0.4 0.25 0.1 1"/>')
    p('      <geom name="tleg4" type="cylinder" pos="-0.35 -0.3 -0.175" size="0.02 0.175" rgba="0.4 0.25 0.1 1"/>')
    p('    </body>')

    # 3 colored cubes on table
    for name, xpos, ypos, mat in [("red_cube", 0.35, 0.0, "red_mat"),
                                   ("green_cube", 0.35, 0.12, "green_mat"),
                                   ("blue_cube", 0.35, -0.12, "blue_mat")]:
        p(f'    <body name="{name}" pos="{xpos} {ypos} 0.395">')
        p(f'      <freejoint name="{name}_freejoint"/>')
        p(f'      <geom name="{name}_geom" type="box" size="0.02 0.02 0.02" material="{mat}" mass="0.05"/>')
        p(f'      <site name="{name}_site" size="0.001" rgba="0 0 0 0"/>')
        p(f'    </body>')

    # Overhead camera
    p('    <camera name="overhead_cam" pos="0.3 0.5 1.3" xyaxes="1 0 0 0 -1 0" fovy="55"/>')

    # Arm
    arm_lines = gen_arm_lines("", 4, mirror=False)
    # Insert arm_base wrapper
    p('    <body name="arm_base" pos="0 0 0.37">')
    p('      <geom name="base_geom" type="cylinder" size="0.05 0.02" rgba="0.3 0.3 0.3 1" mass="1.0"/>')
    for line in arm_lines:
        p(line)
    p('    </body>')

    p('  </worldbody>\n')

    # Contact
    p('  <contact>')
    p('    <pair geom1="l_fingertip" geom2="red_cube_geom" friction="1.0 1.0 0.01 0.01 0.01" solimp="0.9 0.95 0.005"/>')
    p('    <pair geom1="r_fingertip" geom2="red_cube_geom" friction="1.0 1.0 0.01 0.01 0.01" solimp="0.9 0.95 0.005"/>')
    p('    <pair geom1="l_fingertip" geom2="green_cube_geom" friction="1.0 1.0 0.01 0.01 0.01" solimp="0.9 0.95 0.005"/>')
    p('    <pair geom1="r_fingertip" geom2="green_cube_geom" friction="1.0 1.0 0.01 0.01 0.01" solimp="0.9 0.95 0.005"/>')
    p('    <pair geom1="l_fingertip" geom2="blue_cube_geom" friction="1.0 1.0 0.01 0.01 0.01" solimp="0.9 0.95 0.005"/>')
    p('    <pair geom1="r_fingertip" geom2="blue_cube_geom" friction="1.0 1.0 0.01 0.01 0.01" solimp="0.9 0.95 0.005"/>')
    p('    <pair geom1="l_finger_geom" geom2="r_finger_geom" friction="0.5 0.5 0.01 0.01 0.01" solimp="0.9 0.95 0.01" condim="3"/>')
    p('  </contact>\n')

    # Actuator
    p('  <actuator>')
    for line in actuators_7dof(""):
        p(line)
    p('  </actuator>\n')

    # Sensor
    p('  <sensor>')
    for line in sensors_7dof("", "palm"):
        p(line)
    # Add fingertip force sites (referenced in sensors)
    # Note: force sensors need sites; we use geom-based approach
    p('  </sensor>\n')

    p(CLOSE)
    write_file('anthropomorphic_arm.xml', '\n'.join(parts))


# ============================================================================
# FILE 3: Bimanual System (Dual 7-DOF arms + torso)
# ============================================================================
def generate_bimanual():
    parts = []
    p = parts.append

    p(XML_HDR)
    p(OPEN.format(name="bimanual_system"))

    p('  <compiler angle="radian" autolimits="true" integrator="RK4" timestep="0.001"/>\n')

    p('  <option timestep="0.002" gravity="0 0 -9.81" iterations="80" solver="Newton">\n')
    p('    <flag contact="enable" energy="enable"/>\n')
    p('  </option>\n')

    p('  <default>\n')
    p('    <joint armature="0.005"/>\n')
    p('    <geom contype="1" conaffinity="1" friction="0.6 0.02 0.01"/>\n')
    p('  </default>\n')

    p('  <asset>\n')
    p('    <texture type="skybox" builtin="gradient" rgb1="0.3 0.4 0.6" rgb2="0.05 0.05 0.12" width="512" height="512"/>')
    p('    <texture name="floor_tex" type="2d" builtin="checker" rgb1="0.22 0.22 0.22" rgb2="0.32 0.32 0.32" width="512" height="512"/>')
    p('    <material name="floor_mat" texture="floor_tex" texrepeat="10 10" specular="0.1"/>')
    p('    <material name="table_mat" rgba="0.5 0.32 0.12 1" specular="0.3"/>')
    p('    <material name="red_mat" rgba="0.85 0.1 0.1 1"/>')
    p('    <material name="green_mat" rgba="0.1 0.85 0.1 1"/>')
    p('    <material name="blue_mat" rgba="0.1 0.1 0.85 1"/>')
    p('    <material name="yellow_mat" rgba="0.85 0.85 0.1 1"/>')
    p('    <material name="torso_mat" rgba="0.3 0.3 0.35 1"/>')
    p('  </asset>\n')

    p('  <worldbody>')
    p('    <light pos="0 0 3" dir="0 0 -1" diffuse="0.8 0.8 0.8" specular="0.3 0.3 0.3"/>')
    p('    <light pos="-1 1 2" dir="0.3 -0.3 -0.8" diffuse="0.4 0.4 0.4"/>')
    p('    <geom name="floor" type="plane" size="3 3 0.1" material="floor_mat"/>')

    # Large table
    p('    <body name="table" pos="0.5 0 0.35">')
    p('      <geom name="table_top" type="box" size="0.5 0.5 0.025" material="table_mat" mass="12"/>')
    for lx, ly in [(0.45, 0.45), (-0.45, 0.45), (0.45, -0.45), (-0.45, -0.45)]:
        p(f'      <geom name="tleg_{lx}_{ly}" type="cylinder" pos="{lx} {ly} -0.175" size="0.025 0.175" rgba="0.4 0.25 0.1 1"/>')
    p('    </body>')

    # Multiple objects on table
    for name, xpos, ypos, mat in [
        ("red_cube", 0.5, 0.15, "red_mat"),
        ("green_cube", 0.5, -0.15, "green_mat"),
        ("blue_cube", 0.65, 0.0, "blue_mat"),
        ("yellow_cyl", 0.4, 0.0, "yellow_mat"),
    ]:
        if "cyl" in name:
            p(f'    <body name="{name}" pos="{xpos} {ypos} 0.41">')
            p(f'      <freejoint name="{name}_freejoint"/>')
            p(f'      <geom name="{name}_geom" type="cylinder" size="0.02 0.03" material="{mat}" mass="0.06"/>')
        else:
            p(f'    <body name="{name}" pos="{xpos} {ypos} 0.405">')
            p(f'      <freejoint name="{name}_freejoint"/>')
            p(f'      <geom name="{name}_geom" type="box" size="0.02 0.02 0.02" material="{mat}" mass="0.05"/>')
        p(f'      <site name="{name}_site" size="0.001" rgba="0 0 0 0"/>')
        p(f'    </body>')

    # Cameras
    p('    <camera name="overhead_cam" pos="0.5 0.8 1.5" xyaxes="1 0 0 0 -1 0" fovy="55"/>')

    # Torso
    p('    <body name="torso" pos="0 0 0.37">')
    p('      <geom name="torso_base" type="box" size="0.08 0.15 0.06" material="torso_mat" mass="3.0"/>')
    p('      <geom name="torso_back" type="box" size="0.04 0.15 0.15" pos="-0.04 0 0.1" material="torso_mat" mass="2.0"/>')

    # Left arm (at y = +0.25, half shoulder width)
    p('      <body name="L_shoulder_mount" pos="0 0.25 0.18">')
    p('        <geom name="L_shoulder_mount_geom" type="sphere" size="0.03" rgba="0.4 0.4 0.45 1" mass="0.3"/>')
    left_arm = gen_arm_lines("L_", 8, mirror=True)
    for line in left_arm:
        p(line)
    p('      </body>')

    # Right arm (at y = -0.25)
    p('      <body name="R_shoulder_mount" pos="0 -0.25 0.18">')
    p('        <geom name="R_shoulder_mount_geom" type="sphere" size="0.03" rgba="0.4 0.4 0.45 1" mass="0.3"/>')
    right_arm = gen_arm_lines("R_", 8, mirror=False)
    for line in right_arm:
        p(line)
    p('      </body>')

    p('    </body>')  # torso
    p('  </worldbody>\n')

    # Contact
    p('  <contact>')
    for side in ["L", "R"]:
        for obj in ["red_cube", "green_cube", "blue_cube", "yellow_cyl"]:
            p(f'    <pair geom1="{side}_l_fingertip" geom2="{obj}_geom" friction="1.0 1.0 0.01 0.01 0.01" solimp="0.9 0.95 0.005"/>')
            p(f'    <pair geom1="{side}_r_fingertip" geom2="{obj}_geom" friction="1.0 1.0 0.01 0.01 0.01" solimp="0.9 0.95 0.005"/>')
        p(f'    <pair geom1="{side}_l_finger_geom" geom2="{side}_r_finger_geom" condim="3" friction="0.5 0.5 0.01 0.01 0.01"/>')
    # Cross-arm contact for handover
    p('    <pair geom1="L_l_fingertip" geom2="R_l_fingertip" friction="0.8 0.8 0.01 0.01 0.01"/>')
    p('    <pair geom1="L_r_fingertip" geom2="R_r_fingertip" friction="0.8 0.8 0.01 0.01 0.01"/>')
    p('  </contact>\n')

    # Actuator
    p('  <actuator>')
    for line in actuators_7dof("L_"):
        p(line)
    for line in actuators_7dof("R_"):
        p(line)
    p('  </actuator>\n')

    # Sensor
    p('  <sensor>')
    for side in ["L", "R"]:
        for line in sensors_7dof(f"{side}_", f"{side}_palm"):
            p(line)
    p('  </sensor>\n')

    p(CLOSE)
    write_file('bimanual_system.xml', '\n'.join(parts))


# ============================================================================
# FILE 4: Soft Robotic Arm (6-segment, cable-driven)
# ============================================================================
def generate_soft_arm():
    N_SEG = 6
    seg_len = 0.08
    seg_r = 0.04
    cable_r = 0.03
    # Cable angles: 0°, 120°, 240°
    # Moment arms (from geometric derivation):
    # Cable A (0°):   pitch coeff = -r,     roll coeff = 0
    # Cable B (120°): pitch coeff = r/2,    roll coeff = -r*sqrt(3)/2
    # Cable C (240°): pitch coeff = r/2,    roll coeff = +r*sqrt(3)/2
    import math
    r = cable_r
    coeff_A = (-r, 0)
    coeff_B = (r / 2, -r * math.sqrt(3) / 2)
    coeff_C = (r / 2, r * math.sqrt(3) / 2)

    parts = []
    p = parts.append

    p(XML_HDR)
    p(OPEN.format(name="soft_robotic_arm"))

    p('  <compiler angle="radian" autolimits="true" integrator="RK4" timestep="0.0005"/>\n')

    p('  <option timestep="0.001" gravity="0 0 -9.81" iterations="100" solver="Newton">\n')
    p('    <flag contact="enable" energy="enable" clampctrl="enable"/>\n')
    p('  </option>\n')

    p('  <default>\n')
    p('    <joint armature="0.001"/>\n')
    p('    <geom contype="1" conaffinity="1" friction="0.4 0.02 0.01"/>\n')
    p('    <tendon width="0.002" rgba="0.6 0.6 0.6 0.8"/>\n')
    p('  </default>\n')

    p('  <asset>\n')
    p('    <texture type="skybox" builtin="gradient" rgb1="0.45 0.55 0.75" rgb2="0.1 0.12 0.2" width="512" height="512"/>')
    p('    <texture name="floor_tex" type="2d" builtin="checker" rgb1="0.25 0.25 0.28" rgb2="0.35 0.35 0.38" width="512" height="512"/>')
    p('    <material name="floor_mat" texture="floor_tex" texrepeat="8 8" specular="0.1"/>')
    p('    <material name="table_mat" rgba="0.5 0.35 0.15 1" specular="0.3"/>')
    p('    <material name="soft_mat" rgba="0.85 0.55 0.3 0.9" specular="0.1" shininess="0.05"/>')
    p('    <material name="fragile_mat" rgba="1 0.9 0.9 1" specular="0.05"/>')
    p('  </asset>\n')

    p('  <worldbody>')
    p('    <light pos="0 0 2.5" dir="0 0 -1" diffuse="0.7 0.7 0.7" specular="0.3 0.3 0.3"/>')
    p('    <geom name="floor" type="plane" size="2 2 0.1" material="floor_mat"/>')

    # Table
    p('    <body name="table" pos="0 0 0.25">')
    p('      <geom name="table_top" type="box" size="0.4 0.35 0.02" material="table_mat" mass="6"/>')
    p('      <geom name="tleg1" type="cylinder" pos="0.35 0.3 -0.125" size="0.02 0.125" rgba="0.4 0.25 0.1 1"/>')
    p('      <geom name="tleg2" type="cylinder" pos="-0.35 0.3 -0.125" size="0.02 0.125" rgba="0.4 0.25 0.1 1"/>')
    p('      <geom name="tleg3" type="cylinder" pos="0.35 -0.3 -0.125" size="0.02 0.125" rgba="0.4 0.25 0.1 1"/>')
    p('      <geom name="tleg4" type="cylinder" pos="-0.35 -0.3 -0.125" size="0.02 0.125" rgba="0.4 0.25 0.1 1"/>')
    p('    </body>')

    # Fragile objects: low-mass spheres on table
    for i, (x, y) in enumerate([(0.08, 0.05), (-0.05, 0.08), (0.05, -0.06)]):
        p(f'    <body name="fragile_sphere{i}" pos="{x} {y} 0.29">')
        p(f'      <freejoint name="fragile{i}_freejoint"/>')
        p(f'      <geom name="fragile{i}_geom" type="sphere" size="0.015" material="fragile_mat" mass="0.005" solimp="0.5 0.8 0.02" solref="0.04 0.5"/>')
        p(f'      <site name="fragile{i}_site" size="0.001" rgba="0 0 0 0"/>')
        p(f'    </body>')

    # Camera
    p('    <camera name="overhead_cam" pos="0 0.5 1.2" xyaxes="1 0 0 0 -1 0" fovy="55"/>')

    # Soft arm base (mounted vertically on table)
    p('    <body name="soft_base" pos="0 0 0.29">')
    p('      <geom name="soft_base_geom" type="cylinder" size="0.05 0.02" rgba="0.35 0.35 0.4 1" mass="1.0"/>')

    # 6 soft segments
    for s in range(N_SEG):
        indent = 6 + s
        pad = '  ' * indent
        rgba = f"0.85 {0.55 + s*0.03:.2f} {0.3 + s*0.05:.2f} 0.9"
        p(f'{pad}<body name="soft_seg{s}" pos="0 0 {seg_len}">')
        p(f'{pad}  <geom name="soft_seg{s}_geom" type="cylinder" size="{seg_r} {seg_len/2:.4f}" rgba="{rgba}" mass="{0.05 - s*0.003:.3f}"/>')
        p(f'{pad}  <site name="soft_seg{s}_site" size="0.005" rgba="0 1 0 0.3"/>')

        # 3 stacked hinge joints (bend_x, bend_y, twist) with spring-damper
        p(f'{pad}  <joint name="soft_seg{s}_bx" type="hinge" axis="1 0 0" range="-0.4 0.4" damping="2.0" stiffness="8.0" springref="0"/>')
        p(f'{pad}  <joint name="soft_seg{s}_by" type="hinge" axis="0 1 0" range="-0.4 0.4" damping="2.0" stiffness="8.0" springref="0"/>')
        p(f'{pad}  <joint name="soft_seg{s}_tw" type="hinge" axis="0 0 1" range="-0.5 0.5" damping="1.5" stiffness="5.0" springref="0"/>')

        # Cable routing sites (3 at 120° apart)
        for c, angle_deg in enumerate([0, 120, 240]):
            angle = math.radians(angle_deg)
            cx = cable_r * math.cos(angle)
            cy = cable_r * math.sin(angle)
            p(f'{pad}  <site name="cable{s}_c{c}_top" pos="{cx:.4f} {cy:.4f} {seg_len/2:.4f}" size="0.003" rgba="0.6 0.6 0.6 0.5"/>')
            p(f'{pad}  <site name="cable{s}_c{c}_bot" pos="{cx:.4f} {cy:.4f} {-seg_len/2:.4f}" size="0.003" rgba="0.6 0.6 0.6 0.5"/>')

    # End-effector
    d = 6 + N_SEG
    pad = '  ' * d
    p(f'{pad}<body name="soft_ee" pos="0 0 {seg_len}">')
    p(f'{pad}  <geom name="soft_ee_geom" type="sphere" size="0.025" rgba="1 0.6 0.2 1" mass="0.015"/>')
    p(f'{pad}  <site name="soft_ee_site" size="0.026" rgba="1 0.6 0.2 0.3"/>')
    p(f'{pad}  <site name="soft_touch_site" type="sphere" size="0.03" rgba="1 1 0 0.2"/>')
    p(f'{pad}  <camera name="wrist_cam" pos="0.04 0 0.02" xyaxes="0 -1 0 0 0 1" fovy="90"/>')
    p(f'{pad}</body>')

    # Close all segment bodies
    for s in range(N_SEG - 1, -1, -1):
        pad = '  ' * (6 + s)
        p(f'{pad}</body>')

    p('    </body>')  # soft_base
    p('  </worldbody>\n')

    # Tendons: 3 cables × 6 segments = 18 fixed tendons
    p('  <tendon>')
    for s in range(N_SEG):
        for c, (cname, (cp, cr)) in enumerate([("A", coeff_A), ("B", coeff_B), ("C", coeff_C)]):
            p(f'    <fixed name="tendon_s{s}_c{c}" range="0 100">')
            p(f'      <joint joint="soft_seg{s}_bx" coef="{cp:.5f}"/>')
            p(f'      <joint joint="soft_seg{s}_by" coef="{cr:.5f}"/>')
            p(f'    </fixed>')
    p('  </tendon>\n')

    # Contact
    p('  <contact>')
    p('    <pair geom1="soft_ee_geom" geom2="fragile0_geom" friction="0.3 0.3 0.01" solimp="0.5 0.8 0.02" solref="0.04 0.5"/>')
    p('    <pair geom1="soft_ee_geom" geom2="fragile1_geom" friction="0.3 0.3 0.01" solimp="0.5 0.8 0.02" solref="0.04 0.5"/>')
    p('    <pair geom1="soft_ee_geom" geom2="fragile2_geom" friction="0.3 0.3 0.01" solimp="0.5 0.8 0.02" solref="0.04 0.5"/>')
    p('    <pair geom1="soft_ee_geom" geom2="table_top" friction="0.3 0.3 0.01" solimp="0.5 0.8 0.02"/>')
    for s in range(N_SEG):
        for fi in range(3):
            p(f'    <exclude body1="soft_seg{s}" body2="fragile_sphere{fi}"/>')
    p('  </contact>\n')

    # Actuator: tendon tension (force), 18 actuators
    p('  <actuator>')
    for s in range(N_SEG):
        max_force = max(15, 50 - s * 5)  # Distal segments need less force
        for c in range(3):
            p(f'    <motor name="tendon_s{s}_c{c}_act" tendon="tendon_s{s}_c{c}" gear="1" ctrlrange="0 {max_force}" forcerange="0 {max_force}"/>')
    p('  </actuator>\n')

    # Sensor
    p('  <sensor>')
    for s in range(N_SEG):
        p(f'    <jointpos name="soft_seg{s}_bx_pos" joint="soft_seg{s}_bx"/>')
        p(f'    <jointpos name="soft_seg{s}_by_pos" joint="soft_seg{s}_by"/>')
        p(f'    <jointpos name="soft_seg{s}_tw_pos" joint="soft_seg{s}_tw"/>')
    for s in range(N_SEG):
        p(f'    <jointvel name="soft_seg{s}_bx_vel" joint="soft_seg{s}_bx"/>')
        p(f'    <jointvel name="soft_seg{s}_by_vel" joint="soft_seg{s}_by"/>')
        p(f'    <jointvel name="soft_seg{s}_tw_vel" joint="soft_seg{s}_tw"/>')
    p('    <framepos name="soft_ee_pos" objtype="body" objname="soft_ee"/>')
    p('    <framequat name="soft_ee_quat" objtype="body" objname="soft_ee"/>')
    p('    <framelinvel name="soft_ee_linvel" objtype="body" objname="soft_ee"/>')
    p('    <touch name="soft_touch" site="soft_touch_site"/>')
    p('    <accelerometer name="soft_ee_accel" site="soft_ee_site"/>')
    # Tendon length sensors (one per segment, cable A)
    for s in range(N_SEG):
        p(f'    <tendonpos name="tendon_s{s}_len" tendon="tendon_s{s}_c0"/>')
    p('  </sensor>\n')

    p(CLOSE)
    write_file('soft_robotic_arm.xml', '\n'.join(parts))


# ============================================================================
# MAIN
# ============================================================================
if __name__ == '__main__':
    print("Generating MuJoCo MJCF models...")
    generate_hyper_redundant()
    generate_anthropomorphic()
    generate_bimanual()
    generate_soft_arm()
    print("Done! All 4 models generated.")
