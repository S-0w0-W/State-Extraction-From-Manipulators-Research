import networkx as nx
import numpy as np
import open3d as o3d
import copy

from scipy.interpolate import splprep, splev, make_lsq_spline, BSpline

def skeleton_to_graph(skel):
  G = nx.Graph()
  h, w = skel.shape

  for y in range(h):
    for x in range(w):
      if not skel[y, x]:
        continue

      for dy in [-1, 0, 1]:
        for dx in [-1, 0, 1]:
          if dy == 0 and dx == 0:
            continue
          yy, xx = y + dy, x + dx
          if 0 <= yy < h and 0 <= xx < w and skel[yy, xx]:
            G.add_edge((y,x), (yy,xx))
  
  return G

def compute_arclength_param(xyz):
  """
  Compute normalized arc-length parameter u in [0,1] for a 3D point sequence.
  Prevents spirals and drifting in LSQ spline fitting.
  """
  d = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
  u = np.concatenate([[0], np.cumsum(d)])
  u /= u[-1]  # normalize to [0,1]
  return u

def generate_knots(num_ctrl, degree):
  """
  Create the *full* knot vector required by make_lsq_spline.
  """
  # number of internal knots
  n_internal = num_ctrl - degree - 1
  if n_internal < 0:
    raise ValueError("num_ctrl too small for degree")

  # internal knots strictly inside (0,1)
  if n_internal > 0:
    internal = np.linspace(0, 1, n_internal + 2)[1:-1]
  else:
    internal = np.array([])

  # full knot vector
  knots = np.concatenate((
    np.zeros(degree + 1),
    internal,
    np.ones(degree + 1)
  ))
  return knots

def fitBSplineCurve(xyz, num_ctrl=20, degree=3):
  """
  Fit a 3D B-spline with a fixed number of coefficients.

  Returns:
  - spl_x, spl_y, spl_z : BSpline objects
  - knots
  - control point arrays for x, y, z
  """
  # --- 1) Arc-length parameterization ---
  u = compute_arclength_param(xyz)
  x, y, z = xyz[:,0], xyz[:,1], xyz[:,2]

  # --- 2) Build knot vector ---
  knots = generate_knots(num_ctrl, degree)

  # --- 3) Fit separate LSQ spline for each axis ---
  spl_x = make_lsq_spline(u, x, knots, degree)
  spl_y = make_lsq_spline(u, y, knots, degree)
  spl_z = make_lsq_spline(u, z, knots, degree)

  return spl_x, spl_y, spl_z

def fitPolynomialCurve(xyz, poly_degree=5):
  """
  Fit a 3D polynomial curve x(u), y(u), z(u) using arc-length parameterization.

  Returns:
  - poly_x, poly_y, poly_z: callable polynomial objects (np.poly1d)
  - coeffs_x, coeffs_y, coeffs_z: polynomial coefficient arrays
  """
  # --- 1) Arc-length parameterization ---
  u = compute_arclength_param(xyz)
  x, y, z = xyz[:,0], xyz[:,1], xyz[:,2]

  # --- 2) Fit polynomials ---
  coeffs_x = np.polyfit(u, x, poly_degree)
  coeffs_y = np.polyfit(u, y, poly_degree)
  coeffs_z = np.polyfit(u, z, poly_degree)

  # Convert to callable polynomials
  poly_x = np.poly1d(coeffs_x)
  poly_y = np.poly1d(coeffs_y)
  poly_z = np.poly1d(coeffs_z)

  return poly_x, poly_y, poly_z

def curvePointToMid(val, radius = 7.35, length = 240):
  # y = -mx + b
  m = radius/length
  return -1*m*val + radius

def orderPointsByDistance(points, start_at_highest = False):
  """
  Order points along the tentacle using nearest neighbor approach.
  """
  n = len(points)
  if n == 0:
    return
  
  # vertical (y) axis is inverted so most negative val is highest up
  start_idx = np.argmin([coord[2] for coord in points])
  if not start_at_highest:
    # Start from the point furthest from centroid (likely an end)
    centroid = np.mean(points, axis=0)
    distances = np.linalg.norm(points - centroid, axis=1)
    start_idx = np.argmax(distances)
  
  ordered_indices = [start_idx]
  remaining = set(range(n)) - {start_idx}
  
  # Greedy nearest neighbor ordering
  while remaining:
    current = ordered_indices[-1]
    current_point = points[current]
    
    # Find nearest unvisited point
    min_dist = float('inf')
    nearest = None
    for idx in remaining:
      dist = np.linalg.norm(points[idx] - current_point)
      if dist < min_dist:
        min_dist = dist
        nearest = idx
    
    ordered_indices.append(nearest)
    remaining.remove(nearest)
  
  return points[ordered_indices]

def eval_curve(poly_x, poly_y, poly_z, n=500):
  u_fine = np.linspace(0, 1, n)
  curve = np.column_stack([
    poly_x(u_fine),
    poly_y(u_fine),
    poly_z(u_fine)
  ])
  return curve

def draw_spheres(points, colors=None, radius=0.02, resolution=20, show=True):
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