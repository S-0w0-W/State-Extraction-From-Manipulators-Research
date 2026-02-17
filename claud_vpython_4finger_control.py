from vpython import *
from object_detection.ik_finger import find_joints, forward_kinematics, forward_kinematics_world, verify_fk_ik_roundtrip

from math import sin, cos, pi
from functools import reduce
import random, json, os
from claud_FourFingerJointsTransform import FourFingerJointsTransform
import object_detection.utils.helper as helpers
import object_detection.utils.alignment as alignment
import time, numpy as np, open3d as o3d
from datetime import timedelta
from cares_lib.dynamixel.Servo import Servo
from cares_lib.dynamixel.Servo import addresses
import dynamixel_sdk as dxl
import math, copy
from collections import deque
import threading
import queue
from collections import defaultdict
from scipy.spatial.transform import Rotation as Rot

FINGER_WHOLE_CONFIG_FILE = "/home/anyone/Documents/masters/object_detection/configs/fingers_whole/finger_whole_training_setup.json"
RBG_VAL_CONFIG_PATH = "/home/anyone/Documents/masters/object_detection/configs/fingers_whole/rgb_val.yaml"
FINGER_KEYPOINT_AXIS_VAL_CONFIG_PATH = "/home/anyone/Documents/masters/object_detection/configs/fingers_axis/rgb_val.yaml"
FINGER_KEYPOINT_CONFIG_FILE = "/home/anyone/Documents/masters/object_detection/configs/fingers_axis/finger_keypoint_axis_training_setup.json"
FINGER_SEG_MODELS_PATH = "/home/anyone/Documents/masters/object_detection/3d_models/finger/fingers_ply"

SIM_EUCLIDEAN_DIST_JSON_KEY = "simulation"
DETECTION_EUCLIDEAN_DIST_JSON_KEY = "detected"

EUCLIDEAN_DIST_PATH = "/home/anyone/Documents/masters/object_detection/euclidean_dist_and_z_rot_4.json"

# ---------- lengths (mm) ----------
L_val = 43.5
L1 = L2 = L_val
L3 = 60.0
L = (L1, L2, L3)

# ---------- FK in the LOCAL finger frame ----------
def fk_points_local(solution, l):
  l1, l2, l3 = l
  th1, th2, th3 = solution

  fx, fz = sin(th1), cos(th1)
  el  = (l1*fx, 0.0, l1*fz)
  wr  = (el[0] + l2*(fx*cos(th2)), el[1] + l2*sin(th2), el[2] + l2*(fz*cos(th2)))
  t23 = th2 + th3
  tip = (wr[0] + l3*(fx*cos(t23)), wr[1] + l3*sin(t23), wr[2] + l3*(fz*cos(t23)))
  return ((0.0,0.0,0.0), el, wr, tip)

# ---------- scene ----------
scene = canvas(title="4 Fingers – track cube side centers", width=1100, height=680)
scene.up = vector(0, 1, 0)
scene.forward = vector(0, 0, -1)
scene.center = vector(0, 0, 40)
scene.range = 240
scene.autoscale = False

INITIAL_VIEW = {"up":scene.up, "forward":scene.forward, "center":scene.center, "range":scene.range}
def reset_camera():
  scene.up, scene.forward, scene.center, scene.range = \
    INITIAL_VIEW["up"], INITIAL_VIEW["forward"], INITIAL_VIEW["center"], INITIAL_VIEW["range"]

# ---------- four bases on a circle ----------
R = 81.75
BASES = [vector(R,0,0), vector(0,R,0), vector(-R,0,0), vector(0,-R,0)]

# ---------- Finger class ----------
class Finger:
  def __init__(self, base: vector, color_triplet):
    self.base = base
    y_hat = norm(vector(-base.x, -base.y, 0.0))
    z_hat = vector(0,0,1)
    x_hat = cross(y_hat, z_hat)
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
    # print(f"sh:{sh}\nel:{el}\nwr:{wr}\ntp:{tp}")
    self.shoulder.pos = sh
    self.elbow_s.pos = el
    self.wrist_s.pos = wr
    self.tip_s.pos = tp
    self.seg1.pos = sh
    self.seg1.axis = el - sh
    self.seg2.pos = el
    self.seg2.axis = wr - el
    self.seg3.pos = wr
    self.seg3.axis = tp - wr

  def step(self, T_world: vector):
    t_local = self.world_to_local(T_world)
    try:
      sols = find_joints(t_local, L, "radians", limit=pi)
      if sols: 
        self.last_sol = sols[0]
    except ValueError:
      pass
    if self.last_sol is None: 
      return
    joints_local = fk_points_local(self.last_sol, L)
    joints_world = tuple(self.local_to_world(p) for p in joints_local)
    self.update_geom(joints_world)
    return self.last_sol
  
  def set_joint_angles(self, joint_angles: tuple):
    new_points = forward_kinematics_world(
      joint_angles, 
      self.base,
      self.basis,
      L, 
      "degrees"
    )
    joints_world = tuple(vector(*joint) for joint in new_points)
    mid_dist = np.linalg.norm(np.array(new_points[0]) - np.array(new_points[2]))
    bot_dist = np.linalg.norm(np.array(new_points[0]) - np.array(new_points[3]))
    
    self.update_geom(joints_world)

    return mid_dist, bot_dist

# ---------- Dynamixel setup ----------
PORT_NAME = "/dev/ttyUSB1"
DYNAMIXEL_MODEL_NAMES = {
  350: "XL-320", 1190: "XL330-M077-T", 1220: "XC330-T288-T",
  1060: "XL430-W250-T", 1020: "XM430-W350", 320: "MX-106",
  310: "MX-64", 29: "MX-28", 311: "MX-64Protocol2",
  30: "MX-28Protocol2", 321: "MX-106Protocol2", 12: "AX-12A",
  28: "RX-28", 64: "RX-64", 107: "EX-106+"
}

def create_servo(model, port_handler, packet_handler, baudrate, max_val, min_val, id_val) -> Servo:
  if not port_handler.openPort():
    raise IOError(f"Failed to open port")
  if not port_handler.setBaudRate(baudrate):
    raise IOError(f"Failed to change baudrate")
  return Servo(port_handler, packet_handler, 2, id_val, 1, 1023, 1023, max_val, min_val, model)

def modelnumtoname(num):
  return DYNAMIXEL_MODEL_NAMES.get(num)

def servo_search(port, baudrate, expected_num_servos):
  port_handler = dxl.PortHandler(port)
  servos = []
  for protocol in {1, 2}:
    print(f"Searching protocol: {protocol}")
    packet_handler = dxl.PacketHandler(protocol)
    if not port_handler.openPort():
      print("Failed to open port!")
      continue
    if not port_handler.setBaudRate(baudrate):
      print("Failed to change baudrate!")
      continue
    
    for dxl_id in range(1, 20):
      dxl_model_number, dxl_comm_result, dxl_error = packet_handler.ping(port_handler, dxl_id)
      if dxl_comm_result == dxl.COMM_SUCCESS:
        print(f"ID:{dxl_id} Found model: {modelnumtoname(dxl_model_number)}")
        servos.append([dxl_id, modelnumtoname(dxl_model_number), protocol])
        if len(servos) == expected_num_servos:
          break
    port_handler.closePort()
  return servos

def convert_joint(th, bound=4095, units="degrees"):
  if units == "ticks":
    offset = th * bound / (2 * math.pi)
    return round(bound / 2 + offset)
  elif units == "degrees":
    offset = (math.radians(th) / (2 * math.pi)) * bound
    return round(bound / 2 + offset)
  elif units == "radians":
    return th

def move_finger(servos, servo_ticks, group_bulk_write):
  for servo, servo_tick in zip(servos, servo_ticks):
    servo.enable_torque()
    param_goal_position = servo.data_to_bytes(servo_tick, servo.addresses["goal_position_length"])
    dxl_result = group_bulk_write.addParam(
      servo.motor_id, 
      servo.addresses["goal_position"], 
      servo.addresses["goal_position_length"], 
      param_goal_position
    )
    if not dxl_result:
      raise ValueError(f"Failed to setup move command for Dynamixel#{servo.motor_id}")
    
  dxl_comm_result = group_bulk_write.txPacket()
  if dxl_comm_result != dxl.COMM_SUCCESS:
    raise ValueError(f"Failed to send move command to gripper")
  
  # Small delay for command execution
  time.sleep(0.01)
  group_bulk_write.clearParam()

def rotate_list_left(arr, k):
  n = len(arr)
  k = k % n
  return arr[k:] + arr[:k]

def getRandomFingerJointAngles(min_vals=[1798, 2048, 2100], max_vals=[2298, 2400, 2400], bound=4095):
  rand_joint_angles = []
  for count, (min_val, max_val) in enumerate(zip(min_vals, max_vals)):
    angle_range = ((max_val - min_val) / bound) * 360
    rand_angle = random.uniform(0.0, angle_range)
    min_angle = 180 - (angle_range / 2)
    offset_angle = -1 * (180 - (min_angle + rand_angle))
    offset_angle = offset_angle if count == 0 else rand_angle
    rand_joint_angles.append(offset_angle)
  return rand_joint_angles

# def joint_rotation_deviation(rotation_dict, ):
#   match part:
#     case 'top':
      
#     case 'mid':
#     case 'bot':
      
  

def getTransformEuclideanDist(transform, joint_path):
  # re-organise transforms into color groups
  grouped_transforms = defaultdict(list)
  base_part_name = 'top'
  axes = []
  z_rotations = defaultdict(lambda:defaultdict())
  for trans, path in zip(transform, joint_path):
    color, part = path
    after_icp_trans, before_icp_trans = trans
    grouped_transforms[color].append({
      "part_name": part,
      "trans": after_icp_trans,
    })
    
    T_relative = invert_transform(before_icp_trans) @ after_icp_trans
    
    R_icp = T_relative[:3, :3]
    print(R_icp)
    r = Rot.from_matrix(R_icp)
    rotvec = r.as_rotvec()          # radians
    rotvec_deg = np.degrees(rotvec)
    
    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10)
    r = after_icp_trans[:3, :3]
    t = after_icp_trans[:3, 3]
    axis.rotate(r, center=(0,0,0))
    axis.translate(t)
    axes.append(axis)

    print(path)
    print(f"rotation about local X: {rotvec_deg[0]}")
    print(f"rotation about local Y: {rotvec_deg[1]}")
    print(f"rotation about local Z: {rotvec_deg[2]}")
    z_rotations[color][part] = rotvec_deg[2]

  points_data = []
  lines_data = []
  detected_euc_dists = defaultdict(list)
  curr_base = 0
  for color, parts_arr in grouped_transforms.items():
    if len(parts_arr) == 0: continue

    for part in parts_arr:
      part["trans"] = helpers.offset_transform_along_axis(
        part["trans"],
        'z',
        alignment.getPartOffsetTranslation(part['part_name'], True)
      )
    base_index = [i for i, part in enumerate(parts_arr) if part["part_name"] == base_part_name]
    if len(base_index) == 0: continue
    
    base_data = parts_arr.pop(base_index[0])
    other_data_array = parts_arr

    base_pos = helpers.offset_point_from_transform(base_data['trans'], 'z', alignment.getPartOffsetTranslation(base_data['part_name'], True))
    other_poses = [helpers.offset_point_from_transform(data['trans'], 'z', alignment.getPartOffsetTranslation(data['part_name'], True)) for data in other_data_array]

    points_data += [base_pos] + other_poses
    lines_data += [[curr_base, i+curr_base+1] for i in range(len(other_poses))]

    euclidean_dists = helpers.euclidean_distance_between_3d_points(base_pos, other_poses)
    detected_euc_dists[color] = euclidean_dists
    curr_base = len(points_data)

  return detected_euc_dists, points_data, lines_data, z_rotations, axes

def vector_to_tuple(v):
  return (v.x, v.y, v.z)


def invert_transform(T):
  R = T[:3, :3]
  t = T[:3, 3]

  T_inv = np.eye(4)
  T_inv[:3, :3] = R.T
  T_inv[:3, 3] = -R.T @ t
  return T_inv

# ---------- Non-blocking visualization ----------
class Open3DVisualizer:
  def __init__(self):
    self.vis_queue = queue.Queue(maxsize=1)
    self.running = True
    self.thread = threading.Thread(target=self._visualization_loop, daemon=True)
    self.thread.start()
  
  def _visualization_loop(self):
    """Run in separate thread to avoid blocking main loop"""
    while self.running:
      try:
        data = self.vis_queue.get(timeout=0.1)
        if data is not None:
          transforms, aligned_models, pcd = data
          axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10)
          all_items = list(aligned_models) + [pcd, axis]
          
          # Non-blocking visualization with timeout
          vis = o3d.visualization.Visualizer()
          vis.create_window(window_name="Finger Alignment", visible=True)
          for item in all_items:
            vis.add_geometry(item)
          
          # Update for a short time then close
          for _ in range(10):  # Show for ~1 second
            vis.poll_events()
            vis.update_renderer()
            time.sleep(0.1)
          vis.destroy_window()
      except queue.Empty:
        continue
      except Exception as e:
        print(f"Visualization error: {e}")
  
  def show(self, transforms, aligned_models, pcd):
    """Non-blocking - just queue the data"""
    try:
      # Replace old data if queue is full
      if self.vis_queue.full():
        self.vis_queue.get_nowait()
      self.vis_queue.put_nowait((transforms, aligned_models, pcd))
    except:
      pass
  
  def stop(self):
    self.running = False
    self.thread.join(timeout=1.0)
    
def draw_spheres(points, colors=None, radius=5, resolution=20, show=True):
  """
  Draw colored spheres at the given 3D points.

  Args:
    points: (N,3) array-like of xyz coordinates.
    colors: None or (N,3) array-like of RGB floats in [0,1] (one color per point).
      If None, spheres will be blue.
    radius: sphere radius (float).
    resolution: sphere mesh resolution (the higher, the smoother).
    show: if True, call o3d.visualization.draw_geometries at the end.

  Returns:
    List of TriangleMesh objects (one mesh per sphere).
  """
  points = np.asarray(points)
  assert points.ndim == 2 and points.shape[1] == 3

  if colors is None:
    colors = np.tile(np.array([0.0, 0.5, 1.0], dtype=float), (points.shape[0], 1))
  else:
    colors = np.asarray(colors)
    assert colors.shape[0] == points.shape[0] and colors.shape[1] == 3

  # create a base sphere mesh once
  base = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=resolution)
  base.compute_vertex_normals()

  meshes = []
  for p, c in zip(points, colors):
    m = copy.deepcopy(base)      # clone the base sphere
    m.translate(p)               # move to the point
    m.paint_uniform_color(c.tolist())
    meshes.append(m)

  if show:
    o3d.visualization.draw_geometries(meshes)

  return meshes
# ---------- main ----------
if __name__ == "__main__":
  # Setup hardware
  port_handler = dxl.PortHandler(PORT_NAME)
  packet_handler = dxl.PacketHandler(2)
  group_bulk_write = dxl.GroupBulkWrite(port_handler, packet_handler)
  
  # Find servos
  found_servos = servo_search(PORT_NAME, 1000000, 12)
  all_servos = []
  for servo in found_servos:
    all_servos.append(create_servo(
      servo[1], port_handler, packet_handler, 
      1000000, 3080, 1020, servo[0]
    ))

  # Setup fingers
  finger_colors = [
    (color.blue, color.blue, color.blue),
    (color.red, color.red, color.red),
    (color.yellow, color.yellow, color.yellow),
    (color.purple, color.purple, color.purple),
  ]
  fingers = [Finger(b, finger_colors[i % len(finger_colors)]) for i, b in enumerate(BASES)]

  # Assign servos to fingers
  finger_1 = all_servos[:3]
  finger_2 = all_servos[3:6]
  finger_3 = all_servos[6:9]
  finger_4 = all_servos[9:12]
  fingers_servos = [finger_1, finger_2, finger_4, finger_3]
  finger_colors = ["blue", "red", "yellow", "grey"]

  # Rotate if needed
  fingers_servos = rotate_list_left(fingers_servos, 0)

  # Initialize ICP system
  print("Initializing ICP system...")
  ICPFittingObj = FourFingerJointsTransform(
    FINGER_WHOLE_CONFIG_FILE,
    FINGER_KEYPOINT_CONFIG_FILE,
    RBG_VAL_CONFIG_PATH,
    FINGER_KEYPOINT_AXIS_VAL_CONFIG_PATH,
    FINGER_SEG_MODELS_PATH
  )
  ICPFittingObj.initialize()
  print(f"Alignment transforms: {ICPFittingObj.alignment_transforms}\n")

  # Setup non-blocking visualizer
  visualizer = Open3DVisualizer()
  
  SIM_EUCLIDEAN_DIST_JSON_KEY
  DETECTION_EUCLIDEAN_DIST_JSON_KEY

  saved_euc_dists = []
  if os.path.exists(EUCLIDEAN_DIST_PATH):
    with open(EUCLIDEAN_DIST_PATH, "r") as f:
      try:
        saved_euc_dists = json.load(f)
        print(f"saved: {saved_euc_dists}")
        # Ensure we’re working with a list
        if not isinstance(saved_euc_dists, list):
          saved_euc_dists = []
      except json.JSONDecodeError:
        # File is empty or invalid
        saved_euc_dists = []
  else:
    saved_euc_dists = []
  print(saved_euc_dists)

  num_iteration = 100
  try:
    for iteration in range(num_iteration):
      print(f"\n=== Iteration {iteration + 1}/{num_iteration} ===")
      
      # Generate and apply random angles
      all_fingers_angles = []
      sim_euc_dist = defaultdict(list)
      for finger, finger_color in zip(fingers, finger_colors):
        rand_joint_angles = getRandomFingerJointAngles()
        mid_dist, bot_dist = finger.set_joint_angles(tuple(rand_joint_angles))
        sim_euc_dist[finger_color] = [mid_dist, bot_dist]
        all_fingers_angles += rand_joint_angles
      print(f"SIMULATION:\n{sim_euc_dist}\n\n")
      
      # Move physical servos
      all_fingers_servos = reduce(lambda acc, curr: acc + curr, fingers_servos, [])
      all_fingers_ticks = [convert_joint(angle) for angle in all_fingers_angles]
      move_finger(all_fingers_servos, all_fingers_ticks, group_bulk_write)
      
      # Get transforms (this is the potentially slow operation)
      start_time = time.time()
      transforms, aligned_models, pcd, joint_paths = ICPFittingObj.get_joint_transforms()
      transforms_default, aligned_models_default, pcd_default, joint_paths_default = ICPFittingObj.get_joint_transforms_default()
      pcd_default.translate([300, 0, 0])
      aligned_models_default = [model.translate([300, 0 ,0]) for model in aligned_models_default]
      
      duration = time.time() - start_time
      print(f"Transform calculation took: {duration:.2f}s")
      
      # coords = np.array([t[:3, 3] for t in transforms])
      # print("coords", coords)
      # N = len(coords)
      # colors = [
      #   [i / (N - 1),        # R goes 0 → 1
      #   0,                 
      #   1 - i / (N - 1)]    # B goes 1 → 0
      #   for i in range(N)
      # ]
      # medial_rgb = o3d.utility.Vector3dVector(colors)
      # all_medial_meshs = draw_spheres(coords, medial_rgb, show=False, radius=5)
      
      # axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=40)
      # all_items = aligned_models + all_medial_meshs + [pcd, axis]
      # o3d.visualization.draw_geometries(all_items)
      
      detected_euc_dist, points_data, lines_data, z_rot, axes = getTransformEuclideanDist(transforms, joint_paths)
      print(f"DETECTED:\n{detected_euc_dist}\n\n")
      detected_data = {
        'dists': detected_euc_dist,
        'z_rotations': z_rot,
      }
      
      points_data = np.array(points_data)
      lines_data = np.array(lines_data)

      test_point_cloud = o3d.geometry.PointCloud()
      test_point_cloud.points = o3d.utility.Vector3dVector(points_data)
      test_point_cloud.colors = o3d.utility.Vector3dVector([[0, 0, 1] for _ in range(len(points_data))]) # Blue points

      # 2. Plotting Lines
      line_colors = [[1, 0, 0] for _ in range(len(lines_data))] # Red lines

      line_set = o3d.geometry.LineSet()
      line_set.points = o3d.utility.Vector3dVector(points_data)
      line_set.lines = o3d.utility.Vector2iVector(lines_data)
      line_set.colors = o3d.utility.Vector3dVector(line_colors)

      combined_euc_dist_obj = {
        SIM_EUCLIDEAN_DIST_JSON_KEY: sim_euc_dist,
        DETECTION_EUCLIDEAN_DIST_JSON_KEY: detected_data,
      }
      saved_euc_dists.append(combined_euc_dist_obj)
      try:
        with open(EUCLIDEAN_DIST_PATH, "w") as json_file:
          json.dump(saved_euc_dists, json_file, indent=2) # 'indent' for pretty-printing
          print("Data successfully written to output.json")
      except IOError as e:
        print(f"Error writing to file: {e}")

      # Queue visualization (non-blocking)
      # visualizer.show(transforms, aligned_models, pcd)
      axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=40)
      all_items = aligned_models + aligned_models_default + axes + [pcd, pcd_default, axis] + [test_point_cloud, line_set]
      o3d.visualization.draw_geometries(all_items)
      
      # Small delay between iterations
      time.sleep(0.5)
  
  except KeyboardInterrupt:
    print("\nStopping...")
  except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
  finally:
    visualizer.stop()
    print("Cleanup complete")