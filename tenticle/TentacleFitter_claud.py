import numpy as np
import open3d as o3d
from scipy.interpolate import splprep, splev
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


class TentacleCurveFitter:
    """
    Fit a curve to 3D medial axis points of a tentacle.
    Supports both B-spline (piecewise polynomial) and polynomial fitting.
    Inspired by the 2D optimization approach but adapted for 3D.
    """
    
    def __init__(self, points_3d):
        """
        Initialize with 3D points.
        
        Args:
            points_3d: numpy array of shape (n, 3) representing medial axis points
        """
        self.points = np.array(points_3d)
        self.ordered_points = None
        self.spline_params = None
        self.polynomial_params = None
        self.control_points = None
        self.outliers_removed = None
        self.curve_type = None  # 'bspline' or 'polynomial'
        
    def order_points_by_distance(self, start_at_highest = False):
        """
        Order points along the tentacle using nearest neighbor approach.
        Similar to the PCA-based preprocessing in the paper.
        """
        n = len(self.points)
        if n == 0:
            return
        
        # vertical (y) axis is inverted so most negative val is highest up
        start_idx = np.argmin([coord[2] for coord in self.points])
        print(np.argmin([coord[2] for coord in self.points]))
        print(self.points[start_idx])
        print(min([coord[2] for coord in self.points]))
        if not start_at_highest:
            # Start from the point furthest from centroid (likely an end)
            centroid = np.mean(self.points, axis=0)
            distances = np.linalg.norm(self.points - centroid, axis=1)
            start_idx = np.argmax(distances)
        
        ordered_indices = [start_idx]
        remaining = set(range(n)) - {start_idx}
        
        # Greedy nearest neighbor ordering
        while remaining:
            current = ordered_indices[-1]
            current_point = self.points[current]
            
            # Find nearest unvisited point
            min_dist = float('inf')
            nearest = None
            for idx in remaining:
                dist = np.linalg.norm(self.points[idx] - current_point)
                if dist < min_dist:
                    min_dist = dist
                    nearest = idx
            
            ordered_indices.append(nearest)
            remaining.remove(nearest)
        
        self.ordered_points = self.points[ordered_indices]
        return self.ordered_points
    
    def filter_outliers(self, threshold_distance=None, threshold_std=3.0, 
                       use_statistical=True, iterations=1):
        """
        Remove outlier points that deviate significantly from the main curve.
        
        This implements two filtering strategies:
        1. Statistical: Remove points beyond N standard deviations from mean
        2. Distance-based: Remove points beyond a fixed threshold distance
        
        Args:
            threshold_distance: Fixed distance threshold (e.g., 0.1 units). 
                              If None, uses statistical method instead.
            threshold_std: Number of standard deviations for statistical filtering.
                          Default is 3.0 (removes ~0.3% of normal distribution)
            use_statistical: If True, use statistical method; if False, use fixed distance
            iterations: Number of times to apply filtering (useful for aggressive cleaning)
        
        Returns:
            Dictionary with filtered points and statistics
        """
        if self.ordered_points is None:
            self.order_points_by_distance()
        
        working_points = self.ordered_points.copy()
        all_outliers = []
        
        for iteration in range(iterations):
            # Fit a rough initial curve to current points
            try:
                tck, u = splprep(working_points.T, s=0.1, k=min(3, len(working_points)-1))
            except:
                print(f"Warning: Could not fit curve in iteration {iteration+1}")
                break
            
            # Evaluate curve at same parameter values
            curve_points = np.array(splev(u, tck)).T
            
            # Calculate distance from each point to its corresponding curve point
            distances = np.linalg.norm(working_points - curve_points, axis=1)
            
            # Determine which points are outliers
            if use_statistical and threshold_distance is None:
                # Statistical method: mean ± N*std
                mean_dist = np.mean(distances)
                std_dist = np.std(distances)
                threshold = mean_dist + threshold_std * std_dist
                inlier_mask = distances <= threshold
                
                print(f"Iteration {iteration+1} - Statistical filtering:")
                print(f"  Mean distance: {mean_dist:.4f}")
                print(f"  Std deviation: {std_dist:.4f}")
                print(f"  Threshold: {threshold:.4f}")
                
            else:
                # Fixed distance method
                if threshold_distance is None:
                    threshold_distance = 0.1  # Default value
                threshold = threshold_distance
                inlier_mask = distances <= threshold
                
                print(f"Iteration {iteration+1} - Distance filtering:")
                print(f"  Threshold: {threshold:.4f}")
            
            # Identify outliers
            outlier_indices = np.where(~inlier_mask)[0]
            n_outliers = len(outlier_indices)
            
            if n_outliers > 0:
                outliers = working_points[outlier_indices]
                all_outliers.append(outliers)
                working_points = working_points[inlier_mask]
                print(f"  Removed: {n_outliers} outliers ({n_outliers/len(inlier_mask)*100:.1f}%)")
                print(f"  Remaining: {len(working_points)} points")
            else:
                print(f"  No outliers found")
                break
        
        # Update the ordered points
        self.ordered_points = working_points
        
        # Store outlier information
        if all_outliers:
            self.outliers_removed = np.vstack(all_outliers)
        else:
            self.outliers_removed = np.array([]).reshape(0, 3)
        
        return {
            'filtered_points': working_points,
            'outliers': self.outliers_removed,
            'n_removed': len(self.outliers_removed),
            'n_remaining': len(working_points),
            'removal_percentage': len(self.outliers_removed) / len(self.points) * 100
        }
    
    def visualize_outlier_filtering(self):
        """
        Visualize the original points, outliers, and filtered points.
        Useful for tuning the outlier filtering parameters.
        """
        if self.outliers_removed is None:
            print("No outlier filtering has been performed yet.")
            return
        
        fig = plt.figure(figsize=(14, 6))
        
        # Before filtering
        ax1 = fig.add_subplot(121, projection='3d')
        ax1.scatter(self.points[:, 0], self.points[:, 1], self.points[:, 2],
                   c='blue', marker='o', s=30, alpha=0.6, label='All Points')
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        ax1.set_title(f'Before Filtering ({len(self.points)} points)')
        ax1.legend()
        
        # After filtering
        ax2 = fig.add_subplot(122, projection='3d')
        ax2.scatter(self.ordered_points[:, 0], 
                   self.ordered_points[:, 1], 
                   self.ordered_points[:, 2],
                   c='green', marker='o', s=30, alpha=0.6, label='Inliers')
        
        if len(self.outliers_removed) > 0:
            ax2.scatter(self.outliers_removed[:, 0],
                       self.outliers_removed[:, 1],
                       self.outliers_removed[:, 2],
                       c='red', marker='x', s=50, alpha=0.8, label='Outliers')
        
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        ax2.set_zlabel('Z')
        ax2.set_title(f'After Filtering ({len(self.ordered_points)} inliers, '
                     f'{len(self.outliers_removed)} outliers)')
        ax2.legend()
        
        plt.tight_layout()
        plt.show()
    
    def fit_bspline(self, smoothing=0.0, degree=3, num_control_points=None,
                    two_pass_filtering=True, max_jump_distance=None):
        """
        Fit a B-spline curve to the ordered points.
        
        Args:
            smoothing: Smoothing factor (0 = interpolation, >0 = approximation)
                      Larger values = smoother curve but less data fidelity
                      Typical range: 0 to len(points)/10
            degree: Degree of the B-spline (1=linear, 2=quadratic, 3=cubic, 5=quintic)
                   Cubic (3) is most common for smooth curves
            num_control_points: Target number of control points (None = auto)
                               More control points = more detail but harder to optimize
                               The actual number of coefficients will be approximately this value
            two_pass_filtering: If True, perform 2-pass fitting with curve-based filtering
            max_jump_distance: Maximum allowed distance between consecutive curve points.
                             Points beyond this are removed along with all subsequent points.
                             If None, uses 3x median distance between points
        
        Returns:
            Dictionary with spline parameters and control points
            
        Note on num_control_points:
            In B-splines, the number of control points relates to knot spacing.
            - If None: scipy automatically determines based on smoothing
            - If specified: We adjust smoothing to achieve approximately this many control points
            - Minimum: degree + 1 (e.g., 4 for cubic)
            - Maximum: number of data points
        """
        if self.ordered_points is None:
            self.order_points_by_distance()
        
        # Store original points before any filtering
        working_points = self.ordered_points.copy()
        
        # PASS 1: Initial curve fit
        print("\n" + "="*60)
        print("PASS 1: Initial Curve Fitting")
        print("="*60)
        
        self._fit_spline_internal(working_points, smoothing, degree, num_control_points)
        
        # PASS 2: Curve-based filtering and refit
        if two_pass_filtering:
            print("\n" + "="*60)
            print("PASS 2: Curve-Based Filtering & Refitting")
            print("="*60)
            
            filtered_points = self._filter_by_curve_jumps(max_jump_distance)
            
            if len(filtered_points) < len(working_points):
                print(f"\nRefitting curve with {len(filtered_points)} points "
                      f"(removed {len(working_points) - len(filtered_points)} points)")
                self.ordered_points = filtered_points
                self._fit_spline_internal(filtered_points, smoothing, degree, num_control_points)
            else:
                print("\nNo points removed in pass 2, keeping pass 1 fit")
        
        print("\n" + "="*60)
        print("CURVE FITTING COMPLETE")
        print("="*60)
        
        return self.spline_params
    
    def _fit_spline_internal(self, points, smoothing, degree, num_control_points):
        """
        Internal method to perform actual spline fitting.
        """
        n_points = len(points)
        
        # Ensure degree is valid
        max_degree = min(5, n_points - 1)
        if degree > max_degree:
            print(f"Warning: Degree {degree} too high for {n_points} points. Using {max_degree}")
            degree = max_degree
        
        # Handle num_control_points specification
        if num_control_points is not None:
            # Ensure valid range
            min_cp = degree + 1
            max_cp = n_points
            
            if num_control_points < min_cp:
                print(f"Warning: num_control_points must be >= {min_cp} for degree {degree}. Using {min_cp}")
                num_control_points = min_cp
            elif num_control_points > max_cp:
                print(f"Warning: num_control_points cannot exceed {max_cp} points. Using {max_cp}")
                num_control_points = max_cp
            
            # Heuristic: adjust smoothing to get approximately desired control points
            ratio = num_control_points / n_points
            
            if ratio > 0.8:
                smoothing = 0.0
            elif ratio > 0.5:
                smoothing = n_points * 0.01 * (1 - ratio)
            else:
                smoothing = n_points * 0.1 * (1 - ratio)
            
            print(f"Target control points: {num_control_points}")
            print(f"Auto-adjusted smoothing to: {smoothing:.4f}")
        
        # Fit B-spline using scipy
        try:
            tck, u = splprep(points.T, s=smoothing, k=degree)
        except Exception as e:
            print(f"Error fitting spline: {e}")
            print("Trying with increased smoothing...")
            tck, u = splprep(points.T, s=smoothing + n_points*0.1, k=degree)
        
        self.spline_params = {
            'knots': tck[0],
            'coefficients': tck[1],
            'degree': tck[2],
            'u': u
        }
        
        self.control_points = np.array(tck[1]).T
        
        self.curve_type = 'bspline'
        
        print(f"Fitted B-spline with {len(self.control_points)} control points")
        print(f"  Degree: {degree}")
        print(f"  Number of coefficients per dimension: {len(tck[1][0])}")
    
    def _filter_by_curve_jumps(self, max_jump_distance=None):
        """
        Filter points by detecting jumps along the fitted curve.
        Removes points where curve makes sudden jump, plus all subsequent points.
        
        This catches cases where the curve leaves the main tentacle body and
        follows a spurious branch or noise.
        
        Args:
            max_jump_distance: Maximum allowed distance between consecutive curve points
                             If None, auto-calculated as 3x median point spacing
        
        Returns:
            Filtered array of points
        """
        if self.spline_params is None:
            raise ValueError("Must fit spline first")
        
        # Evaluate curve at dense sampling along parameter space
        n_eval = max(200, len(self.ordered_points) * 2)
        u_dense = np.linspace(0, 1, n_eval)
        tck = (
            self.spline_params['knots'],
            self.spline_params['coefficients'],
            self.spline_params['degree']
        )
        curve_points = np.array(splev(u_dense, tck)).T
        
        # Calculate distances between consecutive points on the curve
        curve_dists = np.linalg.norm(np.diff(curve_points, axis=0), axis=1)
        
        # Auto-calculate threshold if not provided
        if max_jump_distance is None:
            median_dist = np.median(curve_dists)
            max_jump_distance = 3.0 * median_dist
            print(f"Auto-calculated max_jump_distance: {max_jump_distance:.4f}")
            print(f"  (3x median curve spacing: {median_dist:.4f})")
        else:
            print(f"Using specified max_jump_distance: {max_jump_distance:.4f}")
        
        # Find first point where curve makes a large jump
        jump_indices = np.where(curve_dists > max_jump_distance)[0]
        
        if len(jump_indices) == 0:
            print("No large jumps detected in fitted curve")
            return self.ordered_points
        
        # Get the first jump location
        first_jump_idx = jump_indices[0]
        first_jump_u = u_dense[first_jump_idx]
        
        print(f"\nDetected jump at parameter u = {first_jump_u:.4f}")
        print(f"  Jump distance: {curve_dists[first_jump_idx]:.4f}")
        print(f"  Location: {first_jump_idx}/{n_eval} along curve")
        
        # Map back to original data points
        # Find which original points correspond to parameter values before the jump
        original_u = self.spline_params['u']
        
        # Keep only points with parameter values before the jump
        keep_mask = original_u <= first_jump_u
        filtered_points = self.ordered_points[keep_mask]
        
        n_removed = len(self.ordered_points) - len(filtered_points)
        print(f"\nRemoving {n_removed} points after jump:")
        print(f"  Kept: {len(filtered_points)} points (0 to u={first_jump_u:.4f})")
        print(f"  Removed: {n_removed} points (u={first_jump_u:.4f} to 1.0)")
        
        # Store removed points for visualization
        if n_removed > 0:
            removed_points = self.ordered_points[~keep_mask]
            if self.outliers_removed is None or len(self.outliers_removed) == 0:
                self.outliers_removed = removed_points
            else:
                self.outliers_removed = np.vstack([self.outliers_removed, removed_points])
        
        return filtered_points
    
    def fit_polynomial(self, degree=10, parametric=True):
        """
        Fit a polynomial curve to the ordered points.
        
        WARNING: Polynomials have global influence - changing one part affects the entire curve.
        They can also "wiggle" excessively and produce poor results at boundaries.
        B-splines are usually better for curve fitting, but polynomials are simpler to understand.
        
        Args:
            degree: Degree of polynomial (3=cubic, 5=quintic, etc.)
                   Higher degree = more flexible but more prone to overfitting
                   WARNING: High degrees (>10) can produce wild oscillations
            parametric: If True, fit separate polynomials for x, y, z vs parameter t
                       If False, fit z as function of x,y (only works for certain shapes)
        
        Returns:
            Dictionary with polynomial coefficients
        """
        if self.ordered_points is None:
            self.order_points_by_distance()
        
        n_points = len(self.ordered_points)
        
        # Limit degree to reasonable range
        max_degree = min(20, n_points - 1)
        if degree > max_degree:
            print(f"Warning: Degree {degree} too high for {n_points} points. Using {max_degree}")
            degree = max_degree
        
        if degree > 10:
            print(f"WARNING: High degree polynomials (>{degree}) can oscillate wildly!")
            print("Consider using B-splines instead with fit_bspline()")
        
        print(f"\nFitting polynomial curve (degree {degree})...")
        
        if parametric:
            # Parametric approach: fit x(t), y(t), z(t) separately
            # Parameter t goes from 0 to 1 along the curve
            t = np.linspace(0, 1, n_points)
            
            # Fit polynomial for each coordinate
            coeffs_x = np.polyfit(t, self.ordered_points[:, 0], degree)
            coeffs_y = np.polyfit(t, self.ordered_points[:, 1], degree)
            coeffs_z = np.polyfit(t, self.ordered_points[:, 2], degree)
            
            self.polynomial_params = {
                'degree': degree,
                'coefficients_x': coeffs_x,
                'coefficients_y': coeffs_y,
                'coefficients_z': coeffs_z,
                'parametric': True,
                't_range': (0, 1)
            }
            
            # For polynomial, coefficients essentially ARE the control
            # Store them in a way that's compatible with our other methods
            self.control_points = np.column_stack([coeffs_x, coeffs_y, coeffs_z])
            
        else:
            print("ERROR: Non-parametric polynomial fitting not implemented for 3D.")
            print("Use parametric=True instead.")
            return None
        
        self.curve_type = 'polynomial'
        
        print(f"Fitted polynomial curve:")
        print(f"  Degree: {degree}")
        print(f"  Coefficients per dimension: {degree + 1}")
        print(f"  Total coefficients: {3 * (degree + 1)}")
        
        return self.polynomial_params
    
    def evaluate_curve(self, num_points=100):
        """
        Evaluate the fitted curve at uniform parameter values.
        Works for both B-spline and polynomial curves.
        
        Args:
            num_points: Number of points to evaluate
            
        Returns:
            Array of shape (num_points, 3) with curve points
        """
        if self.curve_type == 'bspline':
            if self.spline_params is None:
                raise ValueError("Must fit B-spline first using fit_bspline()")
            
            u_new = np.linspace(0, 1, num_points)
            tck = (
                self.spline_params['knots'],
                self.spline_params['coefficients'],
                self.spline_params['degree']
            )
            
            curve_points = splev(u_new, tck)
            return np.array(curve_points).T
            
        elif self.curve_type == 'polynomial':
            if self.polynomial_params is None:
                raise ValueError("Must fit polynomial first using fit_polynomial()")
            
            t = np.linspace(0, 1, num_points)
            
            # Evaluate polynomial for each coordinate
            x = np.polyval(self.polynomial_params['coefficients_x'], t)
            y = np.polyval(self.polynomial_params['coefficients_y'], t)
            z = np.polyval(self.polynomial_params['coefficients_z'], t)
            
            return np.column_stack([x, y, z])
        
        else:
            raise ValueError("No curve fitted yet. Use fit_bspline() or fit_polynomial()")
    
    def compute_fitting_error(self):
        """
        Compute the fitting error similar to the paper's objective function.
        Includes both point-to-curve and curve-to-point distances.
        Works for both B-spline and polynomial curves.
        """
        if self.curve_type is None:
            raise ValueError("Must fit curve first")
        
        # Evaluate curve at dense sampling
        curve_points = self.evaluate_curve(num_points=1000)
        
        # Point-to-curve distances
        distances_p2c = cdist(self.ordered_points, curve_points)
        min_dist_p2c = np.min(distances_p2c, axis=1)
        
        # Curve-to-point distances
        distances_c2p = cdist(curve_points, self.ordered_points)
        min_dist_c2p = np.min(distances_c2p, axis=1)
        
        # Combined error (similar to paper's Equation 9)
        error_p2c = np.sum(min_dist_p2c**2)
        error_c2p = np.mean(min_dist_c2p**2) * len(curve_points)
        
        return {
            'point_to_curve': error_p2c,
            'curve_to_point': error_c2p,
            'total': error_p2c + error_c2p,
            'rmse': np.sqrt((error_p2c + error_c2p) / len(self.ordered_points))
        }
    
    def visualize_with_open3d(self, show_res = False):
        """
        Visualize the original points and fitted curve using Open3D.
        """
        # Create point cloud for original points
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(self.ordered_points)
        pcd.paint_uniform_color([1, 0, 0])  # Red points
        
        # Create line set for the fitted curve
        curve_points = self.evaluate_curve(num_points=100)
        lines = [[i, i+1] for i in range(len(curve_points)-1)]
        
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(curve_points)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        line_set.paint_uniform_color([0, 0, 1])  # Blue curve
        
        # Create spheres for control points
        control_spheres = []
        for cp in self.control_points:
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.02)
            sphere.translate(cp)
            sphere.paint_uniform_color([0, 1, 0])  # Green control points
            control_spheres.append(sphere)
        
        # Visualize
        if show_res:
            o3d.visualization.draw_geometries(
                [pcd, line_set] + control_spheres,
                window_name="Tentacle Curve Fit",
                width=1024,
                height=768
            )
        return line_set
    
    def visualize_with_matplotlib(self, show_passes=False):
        """
        Alternative visualization using matplotlib.
        Works for both B-spline and polynomial curves.
        
        Args:
            show_passes: If True and two-pass filtering was used, show both passes
        """
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Original points
        ax.scatter(self.ordered_points[:, 0], 
                  self.ordered_points[:, 1], 
                  self.ordered_points[:, 2],
                  c='red', marker='o', s=50, label='Data Points', alpha=0.6)
        
        # Outliers if any were removed
        if self.outliers_removed is not None and len(self.outliers_removed) > 0:
            ax.scatter(self.outliers_removed[:, 0],
                      self.outliers_removed[:, 1],
                      self.outliers_removed[:, 2],
                      c='gray', marker='x', s=100, label='Removed Points', alpha=0.5)
        
        # Fitted curve
        curve_points = self.evaluate_curve(num_points=200)
        curve_label = f'Fitted {self.curve_type.upper() if self.curve_type else "Curve"}'
        ax.plot(curve_points[:, 0], 
               curve_points[:, 1], 
               curve_points[:, 2],
               'b-', linewidth=2, label=curve_label)
        
        # Control points (only show for B-splines, polynomial coeffs aren't spatial)
        if self.curve_type == 'bspline' and self.control_points is not None:
            ax.scatter(self.control_points[:, 0],
                      self.control_points[:, 1],
                      self.control_points[:, 2],
                      c='green', marker='^', s=100, label='Control Points')
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.legend()
        
        title_parts = [f'3D Tentacle Curve Fitting ({len(self.ordered_points)} points)']
        if self.curve_type == 'bspline':
            title_parts.append(f'{len(self.control_points)} control points')
        elif self.curve_type == 'polynomial':
            title_parts.append(f'degree {self.polynomial_params["degree"]} polynomial')
        
        ax.set_title('\n'.join(title_parts))
        
        plt.tight_layout()
        plt.show()
    
    def export_curve_model(self, filename='tentacle_model.npz'):
        """
        Export the curve model parameters to a file.
        Works for both B-spline and polynomial curves.
        """
        if self.curve_type is None:
            raise ValueError("Must fit curve first")
        
        if self.curve_type == 'bspline':
            np.savez(filename,
                     curve_type='bspline',
                     knots=self.spline_params['knots'],
                     coefficients_x=self.spline_params['coefficients'][0],
                     coefficients_y=self.spline_params['coefficients'][1],
                     coefficients_z=self.spline_params['coefficients'][2],
                     degree=self.spline_params['degree'],
                     control_points=self.control_points)
        
        elif self.curve_type == 'polynomial':
            np.savez(filename,
                     curve_type='polynomial',
                     degree=self.polynomial_params['degree'],
                     coefficients_x=self.polynomial_params['coefficients_x'],
                     coefficients_y=self.polynomial_params['coefficients_y'],
                     coefficients_z=self.polynomial_params['coefficients_z'])
        
        print(f"Model saved to {filename}")
    
    @staticmethod
    def load_curve_model(filename='tentacle_model.npz'):
        """
        Load a saved curve model.
        """
        data = np.load(filename, allow_pickle=True)
        curve_type = str(data.get('curve_type', 'bspline'))
        
        if curve_type == 'bspline':
            return {
                'curve_type': 'bspline',
                'knots': data['knots'],
                'coefficients': (data['coefficients_x'], 
                               data['coefficients_y'], 
                               data['coefficients_z']),
                'degree': int(data['degree']),
                'control_points': data['control_points']
            }
        elif curve_type == 'polynomial':
            return {
                'curve_type': 'polynomial',
                'degree': int(data['degree']),
                'coefficients_x': data['coefficients_x'],
                'coefficients_y': data['coefficients_y'],
                'coefficients_z': data['coefficients_z']
            }
    
    def compare_methods(self, bspline_params=None, polynomial_degree=None):
        """
        Compare B-spline vs polynomial fitting on the same data.
        
        Args:
            bspline_params: Dict with 'smoothing', 'degree', 'num_control_points'
            polynomial_degree: Polynomial degree to test (e.g., 5, 10, 15)
        """
        if bspline_params is None:
            bspline_params = {'smoothing': 0.1, 'degree': 3, 'num_control_points': 20}
        if polynomial_degree is None:
            polynomial_degree = 10
        
        print("\n" + "="*60)
        print("COMPARING CURVE FITTING METHODS")
        print("="*60)
        
        # Save current state
        original_points = self.ordered_points.copy()
        
        # Test B-spline
        print("\n--- B-SPLINE FITTING ---")
        self.ordered_points = original_points.copy()
        self.fit_bspline(**bspline_params, two_pass_filtering=False)
        bspline_error = self.compute_fitting_error()
        bspline_curve = self.evaluate_curve(200)
        
        # Test Polynomial
        print("\n--- POLYNOMIAL FITTING ---")
        self.ordered_points = original_points.copy()
        self.fit_polynomial(degree=polynomial_degree)
        poly_error = self.compute_fitting_error()
        poly_curve = self.evaluate_curve(200)
        
        # Compare results
        print("\n" + "="*60)
        print("COMPARISON RESULTS")
        print("="*60)
        print(f"\nB-Spline (degree {bspline_params['degree']}):")
        print(f"  RMSE: {bspline_error['rmse']:.6f}")
        print(f"  Control points: {len(self.control_points)}")
        
        print(f"\nPolynomial (degree {polynomial_degree}):")
        print(f"  RMSE: {poly_error['rmse']:.6f}")
        print(f"  Coefficients: {3 * (polynomial_degree + 1)}")
        
        print(f"\nB-spline is {poly_error['rmse']/bspline_error['rmse']:.2f}x better" 
              if bspline_error['rmse'] < poly_error['rmse'] 
              else f"\nPolynomial is {bspline_error['rmse']/poly_error['rmse']:.2f}x better")
        
        # Visualize both
        fig = plt.figure(figsize=(16, 6))
        
        # B-spline plot
        ax1 = fig.add_subplot(121, projection='3d')
        ax1.scatter(original_points[:, 0], original_points[:, 1], original_points[:, 2],
                   c='red', s=30, alpha=0.6, label='Data')
        ax1.plot(bspline_curve[:, 0], bspline_curve[:, 1], bspline_curve[:, 2],
                'b-', linewidth=2, label='B-spline')
        ax1.set_title(f'B-Spline (RMSE: {bspline_error["rmse"]:.4f})')
        ax1.legend()
        
        # Polynomial plot
        ax2 = fig.add_subplot(122, projection='3d')
        ax2.scatter(original_points[:, 0], original_points[:, 1], original_points[:, 2],
                   c='red', s=30, alpha=0.6, label='Data')
        ax2.plot(poly_curve[:, 0], poly_curve[:, 1], poly_curve[:, 2],
                'g-', linewidth=2, label='Polynomial')
        ax2.set_title(f'Polynomial deg={polynomial_degree} (RMSE: {poly_error["rmse"]:.4f})')
        ax2.legend()
        
        plt.tight_layout()
        plt.show()


# Example usage
if __name__ == "__main__":
    # Generate synthetic tentacle-like data for demonstration
    # Replace this with your actual depth camera data
    t = np.linspace(0, 4*np.pi, 120)
    x = np.sin(t) * (1 + 0.3*np.sin(5*t))
    y = np.cos(t) * (1 + 0.3*np.sin(5*t))
    z = t * 0.3
    
    # Add some noise to simulate real data
    noise = np.random.normal(0, 0.05, (120, 3))
    points_3d = np.column_stack([x, y, z]) + noise
    
    # Add some outliers to demonstrate filtering
    n_outliers = 10
    outlier_indices = np.random.choice(120, n_outliers, replace=False)
    points_3d[outlier_indices] += np.random.normal(0, 0.3, (n_outliers, 3))
    
    # Add a "tail" of spurious points to demonstrate pass 2 filtering
    # This simulates when the tentacle tracking picks up noise at the end
    tail_start = 90
    points_3d[tail_start:] += np.random.normal([0.5, 0.5, 0], 0.2, (len(points_3d)-tail_start, 3))
    
    print("="*60)
    print("TENTACLE CURVE FITTING DEMO")
    print("="*60)
    
    # Initialize fitter
    fitter = TentacleCurveFitter(points_3d)
    print(f"\nLoaded {len(points_3d)} points")
    
    # Order points along tentacle
    print("\nStep 1: Ordering points along tentacle path...")
    fitter.order_points_by_distance()
    
    # Filter outliers (PASS 1 of filtering)
    print("\nStep 2: Filtering outliers (Pass 1)...")
    filter_stats = fitter.filter_outliers(
        threshold_std=2.5,
        use_statistical=True,
        iterations=1
    )
    
    # Visualize initial filtering
    fitter.visualize_outlier_filtering()
    
    # OPTION 1: B-SPLINE FITTING (RECOMMENDED)
    print("\n" + "="*60)
    print("OPTION 1: B-SPLINE FITTING (RECOMMENDED)")
    print("="*60)
    params_bspline = fitter.fit_bspline(
        smoothing=0.1,
        degree=3,
        num_control_points=25,
        two_pass_filtering=True,
        max_jump_distance=None
    )
    
    error_bspline = fitter.compute_fitting_error()
    print(f"\nB-Spline Fitting Quality:")
    print(f"  RMSE: {error_bspline['rmse']:.4f}")
    
    fitter.visualize_with_matplotlib()
    fitter.export_curve_model('tentacle_bspline.npz')
    
    # OPTION 2: POLYNOMIAL FITTING (FOR COMPARISON)
    print("\n" + "="*60)
    print("OPTION 2: POLYNOMIAL FITTING")
    print("="*60)
    print("WARNING: Polynomials often produce inferior results!")
    print("They have global influence and can oscillate wildly.\n")
    
    # Reset to use clean points
    fitter.ordered_points = fitter.points[fitter.points[:, 0].argsort()]  # Simple sort
    fitter.filter_outliers(threshold_std=2.5)
    
    params_poly = fitter.fit_polynomial(degree=10)
    
    error_poly = fitter.compute_fitting_error()
    print(f"\nPolynomial Fitting Quality:")
    print(f"  RMSE: {error_poly['rmse']:.4f}")
    
    fitter.visualize_with_matplotlib()
    fitter.export_curve_model('tentacle_polynomial.npz')
    
    # OPTION 3: COMPARISON MODE
    print("\n" + "="*60)
    print("OPTION 3: SIDE-BY-SIDE COMPARISON")
    print("="*60)
    
    # Reset and prepare data
    fitter_compare = TentacleCurveFitter(points_3d)
    fitter_compare.order_points_by_distance()
    fitter_compare.filter_outliers(threshold_std=2.5)
    
    # Compare methods
    fitter_compare.compare_methods(
        bspline_params={'smoothing': 0.1, 'degree': 3, 'num_control_points': 20},
        polynomial_degree=10
    )
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print("\nB-Splines are usually better because:")
    print("  ✓ Local control - changing one area doesn't affect distant areas")
    print("  ✓ Stable - don't oscillate wildly like high-degree polynomials")
    print("  ✓ Flexible - can represent complex shapes with reasonable parameters")
    print("\nPolynomials might be better when:")
    print("  ✓ You need simple mathematical expressions")
    print("  ✓ Data is very smooth and well-behaved")
    print("  ✓ You're explaining results to non-technical audience")
    print("\nFor tentacle tracking: USE B-SPLINES!")
    
    print("\n" + "="*60)
    print("USAGE WITH YOUR DATA")
    print("="*60)
    print("\n# Load your depth camera data")
    print("points = np.load('your_tentacle_points.npy')")
    print("\n# Fit with B-spline (recommended)")
    print("fitter = TentacleCurveFitter(points)")
    print("fitter.order_points_by_distance()")
    print("fitter.filter_outliers(threshold_std=2.5)")
    print("fitter.fit_bspline(num_control_points=20, two_pass_filtering=True)")
    print("\n# OR fit with polynomial (not recommended)")
    print("fitter.fit_polynomial(degree=10)")
    print("\n# Visualize and export")
    print("fitter.visualize_with_open3d()")
    print("fitter.export_curve_model('my_tentacle.npz')")