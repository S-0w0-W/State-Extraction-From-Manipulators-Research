from vpython import *
from object_detection.ik_finger import find_joints, forward_kinematics, forward_kinematics_world, verify_fk_ik_roundtrip

from math import sin, cos, pi
from functools import reduce
import random, os, json, sys
from FourFingerJointsTransform import FourFingerJointsTransform

import time, numpy as np, open3d as o3d
from datetime import timedelta
from cares_lib.dynamixel.Servo import Servo
from cares_lib.dynamixel.Servo import addresses
import dynamixel_sdk as dxl
import math
import copy
from collections import deque

FINGER_WHOLE_CONFIG_FILE = "/home/anyone/Documents/masters/object_detection/configs/fingers_whole/finger_whole_training_setup.json"
RBG_VAL_CONFIG_PATH = "/home/anyone/Documents/masters/object_detection/configs/fingers_whole/rgb_val.yaml"
FINGER_KEYPOINT_AXIS_VAL_CONFIG_PATH = "/home/anyone/Documents/masters/object_detection/configs/fingers_axis/rgb_val.yaml"
FINGER_KEYPOINT_CONFIG_FILE = "/home/anyone/Documents/masters/object_detection/configs/fingers_axis/finger_keypoint_axis_training_setup.json"
FINGER_SEG_MODELS_PATH = "/home/anyone/Documents/masters/object_detection/3d_models/finger/fingers_ply"

HARDCODE_KEYPOINT_RMSE_COMAPARE_PATH = "/home/anyone/Documents/masters/object_detection/hardcode_keypoint_rmse_compare.json"
# ---------- lengths (mm) ----------
L1 = L2 = 45.0
L3 = 70.0
L = (L1, L2, L3)

# ---------- FK in the LOCAL finger frame (shoulder at origin, +Y = joint axis) ----------
def fk_points_local(solution, l):
    l1, l2, l3 = l
    th1, th2, th3 = solution

    fx, fz = sin(th1), cos(th1)   # forward axis after yaw about +Y by th1
    el  = (l1*fx,                      0.0,                 l1*fz)
    wr  = (el[0] + l2*(fx*cos(th2)),   el[1] + l2*sin(th2),   el[2] + l2*(fz*cos(th2)))
    t23 = th2 + th3
    tip = (wr[0] + l3*(fx*cos(t23)),   wr[1] + l3*sin(t23),   wr[2] + l3*(fz*cos(t23)))
    return ((0.0,0.0,0.0), el, wr, tip)

# ---------- scene ----------
scene = canvas(title="4 Fingers — track cube side centers (keyboard)", width=1100, height=680)
scene.up = vector(0, 1, 0)
scene.forward = vector(0, 0, -1)
scene.center = vector(0, 0, 40)
scene.range = 240
scene.autoscale = False

# save initial camera to allow reset
INITIAL_VIEW = {"up":scene.up, "forward":scene.forward, "center":scene.center, "range":scene.range}
def reset_camera():
    scene.up, scene.forward, scene.center, scene.range = \
        INITIAL_VIEW["up"], INITIAL_VIEW["forward"], INITIAL_VIEW["center"], INITIAL_VIEW["range"]

# ---------- four bases on a circle (xy plane) ----------
R = 81.75
BASES = [vector(R,0,0), vector(0,R,0), vector(-R,0,0), vector(0,-R,0)]

# ---------- Finger class with inward-oriented shoulder axis (+Y inward) ----------
class Finger:
    def __init__(self, base: vector, color_triplet):
        self.base = base
        y_hat = norm(vector(-base.x, -base.y, 0.0))  # inward radial
        z_hat = vector(0,0,1)
        x_hat = cross(y_hat, z_hat)                  # right-handed
        self.basis = (x_hat, y_hat, z_hat)

        c1, c2, c3 = color_triplet
        self.shoulder = sphere(pos=base, radius=2)
        self.elbow_s  = sphere(pos=base, radius=2)
        self.wrist_s  = sphere(pos=base, radius=2)
        self.tip_s    = sphere(pos=base, radius=2)
        self.seg1 = cylinder(pos=base, axis=vector(0,0,0), color=c1, radius=1)
        self.seg2 = cylinder(pos=base, axis=vector(0,0,0), color=c2, radius=1)
        self.seg3 = cylinder(pos=base, axis=vector(0,0,0), color=c3, radius=1)
        self.last_sol = None

    def world_to_local(self, Pw: vector):
        x_hat, y_hat, z_hat = self.basis
        d = Pw - self.base
        return [dot(d, x_hat), dot(d, y_hat), dot(d, z_hat)]

    def local_to_world(self, Pl):
        x_hat, y_hat, z_hat = self.basis
        return self.base + x_hat*Pl[0] + y_hat*Pl[1] + z_hat*Pl[2]

    def update_geom(self, joints_world):
        sh, el, wr, tp = joints_world
        self.shoulder.pos = sh; self.elbow_s.pos = el; self.wrist_s.pos = wr; self.tip_s.pos = tp
        joints_coord = [[coord.x, coord.y, coord.z] for coord in [sh, el, wr, tp]]
        mid_dist = np.linalg.norm(np.array(joints_coord[0]) - np.array(joints_coord[2]))
        bot_dist = np.linalg.norm(np.array(joints_coord[0]) - np.array(joints_coord[3]))
        print(f"mid: {mid_dist}\nbot: {bot_dist}\n\n")
        self.seg1.pos = sh; self.seg1.axis = el - sh
        self.seg2.pos = el; self.seg2.axis = wr - el
        self.seg3.pos = wr; self.seg3.axis = tp - wr

    def step(self, T_world: vector):
        t_local = self.world_to_local(T_world)
        try:
            sols = find_joints(t_local, L, "radians", limit=pi)
            if sols: self.last_sol = sols[0]
        except ValueError:
            pass
        if self.last_sol is None: return
        joints_local = fk_points_local(self.last_sol, L)
        joints_world = tuple(self.local_to_world(p) for p in joints_local)

        self.update_geom(joints_world)

        return (self.last_sol)
    
    # angles are in order from base to tip
    def set_joint_angles(self, joint_angles: tuple):
        new_points = forward_kinematics_world(
            joint_angles, 
            self.base,      # Already stored!
            self.basis,     # Already stored!
            L, 
            "degrees"
        )
        self.update_geom(tuple(vector(*joint) for joint in new_points))
        
        return new_points

# ---------- the cube ----------
S = 50  # edge length (mm)
cube = box(pos=vector(0,0,120), size=vector(S,S,S), color=vector(0.8,0.8,0.9),
           opacity=0.3, axis=vector(S,0,0), up=vector(0,0,1))  # axis magnitude = length

# face centers mapped to WORLD ±X/±Y (auto-correct signs)
def lateral_face_centers_world(b: box):
    ex = norm(b.axis)              # length direction
    ey = norm(b.up)                # height direction
    ew = norm(cross(ex, ey))       # width direction (right-handed)
    Lh = b.length/2.0              # half-length
    Wh = b.width/2.0               # half-width

    # Ensure +X face points toward world +X
    if dot(ex, vector(1,0,0)) >= 0:
        f_posx = b.pos + ex*Lh
        f_negx = b.pos - ex*Lh
    else:
        f_posx = b.pos - ex*Lh
        f_negx = b.pos + ex*Lh

    # Ensure +Y face points toward world +Y
    if dot(ew, vector(0,1,0)) >= 0:
        f_posy = b.pos + ew*Wh
        f_negy = b.pos - ew*Wh
    else:
        f_posy = b.pos - ew*Wh
        f_negy = b.pos + ew*Wh

    return f_posx, f_posy, f_negx, f_negy  # order: +X, +Y, -X, -Y

# Optional tiny markers at face centers (handy for debugging)
markers = [sphere(radius=1.8, color=color.white, opacity=0.7) for _ in range(4)]

wtext(text="Move cube: A/D=±X, W/S=±Y, E/Q=±Z. Hold Shift for faster. R=reset cube + camera.\n"
           "Each finger tracks the world +X, +Y, -X, -Y face centers respectively.\n")

# ---------- keyboard handling ----------
pressed = set()
def on_keydown(evt): pressed.add(evt.key.lower())
def on_keyup(evt):   pressed.discard(evt.key.lower())
scene.bind('keydown', on_keydown)
scene.bind('keyup', on_keyup)

STEP = 5
FAST = 2.5
def is_shift_down(): return any('shift' in k for k in pressed)

def step_vec():
    s = FAST if is_shift_down() else STEP
    dx = dy = dz = 0.0
    if 'a' in pressed: dx += s
    if 'd' in pressed: dx -= s
    if 'w' in pressed: dy += s
    if 's' in pressed: dy -= s
    if 'e' in pressed: dz += s
    if 'q' in pressed: dz -= s
    return vector(dx, dy, dz)

def reset_all():
    cube.pos = vector(0,0,90)
    cube.axis = vector(1,0,0)      # set direction first…
    cube.up   = vector(0,0,1)
    cube.length = S                 # …then restore magnitudes
    cube.height = S
    cube.width  = S
    reset_camera()



L_val = 43.5
L1 = L2 = L_val #segment length mm
L3 = 60.0 #last segment length mm ~ center of tip
L = (L1, L2, L3)

# This is the list of all the protocols that are supported by the SDK
PROTOCOLS = {
    1,
    2
}
PORT_NAME = "/dev/ttyUSB1"  # Change this to your port name
# Contains the unique model number for each servo type
DYNAMIXEL_MODEL_NAMES = {
    350: "XL-320",
    1190: "XL330-M077-T",
    1220: "XC330-T288-T",
    1060: "XL430-W250-T",
    1020: "XM430-W350",
    320: "MX-106",
    310: "MX-64",
    29: "MX-28",
    311: "MX-64Protocol2",
    30: "MX-28Protocol2",
    321: "MX-106Protocol2",
    12: "AX-12A",
    28: "RX-28",
    64: "RX-64",
    107: "EX-106+"
}
def create_servo(model, port_handler, packet_handler, baudrate, max, min, id) -> Servo:
    if not port_handler.openPort():
        error_message = f"Failed to open port"
        raise IOError(error_message)
    if not port_handler.setBaudRate(baudrate):
        error_message = f"Failed to change the baudrate"
        raise IOError(error_message)
    return Servo(
        port_handler,
        packet_handler,
        2,
        id,
        1,
        1023,
        1023,
        max,
        min,
        model,
    )
def modelnumtoname(num):
    return DYNAMIXEL_MODEL_NAMES.get(num)

def servo_search(port, baudrate, expected_num_servos):
    port_handler = dxl.PortHandler(port)
    servos = []
    for protocol in PROTOCOLS:
        print(f"Searching protocol: {protocol}")
        packet_handler = dxl.PacketHandler(protocol)
        if port_handler.openPort():
            print("Succeeded to open the port!")
        else:
            print("Failed to open the port!")
        if port_handler.setBaudRate(baudrate):
            print("Succeeded to change the baudrate!")
        else:
            print("Failed to change the baudrate!")
        for dxl_id in range(1,20):
            dxl_model_number, dxl_comm_result, dxl_error = packet_handler.ping(port_handler, dxl_id)
            if dxl_comm_result == dxl.COMM_SUCCESS:
                print(f"ID:{dxl_id} Found Dynamixel model number: {dxl_model_number} as model: {modelnumtoname(dxl_model_number)}")
                servos.append([dxl_id, modelnumtoname(dxl_model_number), protocol])
                print("once")
                if len(servos) == expected_num_servos:
                    break
            elif dxl_comm_result != dxl.COMM_RX_TIMEOUT:
                print(f"ID:{dxl_id} Communication error: {packet_handler.getTxRxResult(dxl_comm_result)}")
        port_handler.closePort()
    return servos
def move_velocity(servo, velocity):
    dxl_comm_result, dxl_error = servo.packet_handler.write4ByteTxRx(servo.port_handler, servo.motor_id, servo.addresses["goal_velocity"], velocity)
    if dxl_comm_result != dxl.COMM_SUCCESS:
        print(f"Failed to set velocity: {servo.packet_handler.getTxRxResult(dxl_comm_result)}")
    else:
        print(f"Velocity set to {velocity} for servo ID {servo.motor_id}")

def convert_joint(th, bound = 4095, units = "degrees"):
    """
    if convert is set to 1: Converts joint angles to bound mapping 
    if convert is set to 0: Converts joint angles to relative degree offset
    """
    if units == "ticks":
        offset = th*bound/(2*math.pi)
        return round(bound/2 + offset)#absolute
    elif units == "degrees":
        offset = (math.radians(th)/(2*math.pi))*bound
        return round(bound/2 + offset) #offset
    elif units == "radians":
        return th

def move_finger(servos, servo_ticks):
    for servo, servo_tick in zip(servos, servo_ticks):
        servo.enable_torque()

        param_goal_position = servo.data_to_bytes(servo_tick, servo.addresses["goal_position_length"])
        dxl_result = group_bulk_write.addParam(servo.motor_id, servo.addresses["goal_position"], servo.addresses["goal_position_length"], param_goal_position)

        if not dxl_result:
            error_message = f"Gripper#{1}: Failed to setup move command for Dynamixel#{servo.motor_id}"
            raise ValueError(error_message)
    
    dxl_comm_result = group_bulk_write.txPacket()
    if dxl_comm_result != dxl.COMM_SUCCESS:
        error_message = f"Gripper#{1}: Failed to send move command to gripper"
        raise ValueError(error_message)
    
    start_time = time.perf_counter()
    while time.perf_counter() < start_time + 0.01:
        pass
    group_bulk_write.clearParam()

def rotate_list_left(arr, k):
    """Rotates a list to the left by k positions."""
    n = len(arr)
    k = k % n  # Handle cases where k is greater than n
    return arr[k:] + arr[:k]

def getRandomFingerJointAngles(min_vals = [1798, 2048, 2100], max_vals = [2298, 2400, 2400], bound = 4095):
    bound
    rand_joint_angles = []
    count = 0
    for min_val, max_val in zip(min_vals, max_vals):
        angle_range = ((max_val - min_val)/bound)*360
        rand_angle = random.uniform(0.0, angle_range)
        
        min_angle = 180 - (angle_range/2)
        offset_angle = -1*(180 - (min_angle + rand_angle))

        offset_angle = offset_angle if count == 0 else rand_angle 
        rand_joint_angles.append(offset_angle)
        count += 1
    return rand_joint_angles

def vector_to_tuple(v):
    return (v.x, v.y, v.z)

# ---------- main loop ----------
[1798, 2048, 2100, 1798, 2048, 2100, 1798, 2048, 2100, 1798, 2048, 2100]
[2298, 2300, 2300, 2298, 2300, 2300, 2298, 2300, 2300, 2298, 2300, 2300]

port_handler = dxl.PortHandler(PORT_NAME)
packet_handler = dxl.PacketHandler(2)
group_bulk_write = dxl.GroupBulkWrite(port_handler, packet_handler)
group_bulk_read = dxl.GroupBulkRead(port_handler, packet_handler)

# find and create servo object array
found_servos = servo_search(PORT_NAME, 1000000, 12)
all_servos = []
for servo in found_servos:
    all_servos.append(create_servo(servo[1], port_handler, packet_handler, 1000000, 3080, 1020, servo[0]))

# sim fingers
# make 4 fingers (distinct colors)
finger_colors = [
    (color.blue,   color.blue, color.blue),
    (color.red, color.red,  color.red),
    (color.yellow,color.yellow,  color.yellow),
    (color.purple, color.purple, color.purple),
]
fingers = [Finger(b, finger_colors[i % len(finger_colors)]) for i, b in enumerate(BASES)]

# assign servo to relative finger
finger_1 = all_servos[:3]   # blue
finger_2 = all_servos[3:6]  # red
finger_3 = all_servos[6:9]  # grey
finger_4 = all_servos[9:12] # yellow
fingers_servos = [finger_1, finger_2, finger_4 ,finger_3]
finger_colors = ["blue", "red", "yellow", "grey"]

# rotate servos array until the right finger matches up
fingers_servos = rotate_list_left(fingers_servos, 0)
finger_colors = rotate_list_left(finger_colors, 0)

if __name__ == "__main__":

    # Init fingers
    f_posx, f_posy, f_negx, f_negy = lateral_face_centers_world(cube)
    face_targets = [f_posx, f_posy, f_negx, f_negy]
    for finger, target_pos in zip(fingers, face_targets):
        finger.step(target_pos)

    ICPFittingObj = FourFingerJointsTransform(
        FINGER_WHOLE_CONFIG_FILE,
        FINGER_KEYPOINT_CONFIG_FILE,
        RBG_VAL_CONFIG_PATH,
        FINGER_KEYPOINT_AXIS_VAL_CONFIG_PATH,
        FINGER_SEG_MODELS_PATH
    )
    ICPFittingObj.initialize()
    print(f"alignment_transforms: {ICPFittingObj.alignment_transforms}\n\n")
    
    saved_rmse = []
    if os.path.exists(HARDCODE_KEYPOINT_RMSE_COMAPARE_PATH):
        with open(HARDCODE_KEYPOINT_RMSE_COMAPARE_PATH, "r") as f:
            try:
                saved_rmse = json.load(f)
                print(f"saved: {saved_rmse}")
                # Ensure we’re working with a list
                if not isinstance(saved_rmse, list):
                    saved_rmse = []
            except json.JSONDecodeError:
                # File is empty or invalid
                saved_rmse = []
    else:
        saved_rmse = []
    
    for i in range(50):
        # draw out in sim
        all_fingers_angles = []
        for finger, target_pos, finger_color in zip(fingers, fingers_servos, finger_colors):
            print(finger_color)
            rand_joint_angles = getRandomFingerJointAngles()
            finger.set_joint_angles(tuple(rand_joint_angles))
            all_fingers_angles += rand_joint_angles
        print(all_fingers_angles)

        # move servos to reflect sim
        all_fingers_servos = reduce(lambda acc, curr: acc + curr, fingers_servos, [])
        # all_fingers_ticks = [convert_joint(angle) for angle in angles_zero] * len(fingers_servos)
        all_fingers_ticks = [convert_joint(angle) for angle in all_fingers_angles]

        move_finger(all_fingers_servos, all_fingers_ticks)

        transforms, aligned_models, pcd,_ = ICPFittingObj.get_joint_transforms_compare()
        axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10)
        all_items = list(aligned_models) + [pcd, axis]
        o3d.visualization.draw_geometries(all_items)
        
        pcd_arr = []
        init_res, pcd = ICPFittingObj.get_joint_transforms_compare()
        count = 0
        all_aligned_models = []
        
        combined_hardcode_keypoint_rmse = {}
        for init_method, icp_res_arr_rmse in init_res.items():
            print(init_method)
            icp_res_arr, rmse = icp_res_arr_rmse
            print(rmse)
            combined_hardcode_keypoint_rmse[init_method] = rmse
            
            for icp_res in icp_res_arr:
                path, transform, aligned_model = icp_res
                aligned_model.translate((count*300, 0, 0))
                all_aligned_models.append(aligned_model)
            pcd_copy = copy.deepcopy(pcd)
            pcd_copy.translate((count*300, 0, 0))
            pcd_arr.append(pcd_copy)
            count += 1
            
        axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10)
        all_items = list(all_aligned_models) + pcd_arr + [axis]
        o3d.visualization.draw_geometries(all_items)
        
        saved_rmse.append(combined_hardcode_keypoint_rmse)
        try:
            with open(HARDCODE_KEYPOINT_RMSE_COMAPARE_PATH, "w") as json_file:
                json.dump(saved_rmse, json_file, indent=2) # 'indent' for pretty-printing
                print("Data successfully written to output.json")
        except IOError as e:
            print(f"Error writing to file: {e}")

        # input("")

