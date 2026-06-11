import numpy as np
import pandas as pd
from scipy.optimize import minimize
from pyglet.gl import GL_POINTS

# Assuming these functions are in a file named pure_pursuit_planner.py
from pure_pursuit_planner import nearest_point_on_trajectory, first_point_on_trajectory_intersecting_circle, get_actuation

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel, ConstantKernel


class OpponentDetection:
    """A simple data class to hold processed opponent information."""
    def __init__(self, s, state, time_idx):
        self.s = s
        self.state = state
        self.time = time_idx


class PredictiveSpliner:
    """
    An autonomous racing planner that models an opponent's behavior, uses LIDAR scans
    to respect track boundaries, and plans optimal, collision-free trajectories.
    """
    def __init__(self, conf, wb):
        self.conf = conf
        self.wheelbase = wb
        self.race_line_waypoints = np.loadtxt(conf.wpt_path, delimiter=conf.wpt_delim, skiprows=conf.wpt_rowskip)
        self.s_raceline = self.race_line_waypoints[:, 0]
        self.track_length = self.s_raceline[-1]
        
        self.lap_count = 0
        self.state_history = []
        self.lookahead_distance = 2.0
        self.vgain = 1.375
        self.overtake_speed_increment = 1.0

        self.drawn_waypoints = []
        self.drawn_evasive_path = []

        self.frame_count = 0
        self.gpr_d_model = None
        self.gpr_vs_model = None
        self.binned_detections = {}
        self.delta_s = 0.5
        self.evasive_path = None
        self.maneuver_saved = False # Flag to save path only once per maneuver

    # --------------------------------------------------------------------------
    ## Helper Methods
    # --------------------------------------------------------------------------

    def _get_frenet_state(self, state):
        pos = np.array([state['x'], state['y']])
        vel = np.array([state['vx'], state['vy']])
        _, nearest_dist, t, nearest_idx = nearest_point_on_trajectory(pos, self.race_line_waypoints[:, 1:3])
        s_start = self.s_raceline[nearest_idx]
        s_end_idx = (nearest_idx + 1) % len(self.s_raceline)
        s_end = self.s_raceline[s_end_idx]
        if s_end < s_start: s_end += self.track_length
        current_s_val = s_start + t * (s_end - s_start)
        unrolled_s = current_s_val + state.get('lap_count', self.lap_count) * self.track_length
        p1 = self.race_line_waypoints[nearest_idx, 1:3]
        p2 = self.race_line_waypoints[s_end_idx, 1:3]
        track_vector = p2 - p1
        agent_vector = pos - p1
        cross_product_z = track_vector[0] * agent_vector[1] - track_vector[1] * agent_vector[0]
        sign = np.sign(cross_product_z) if cross_product_z != 0 else 1.0
        d_val = sign * nearest_dist
        track_magnitude = np.linalg.norm(track_vector)
        vs_val = np.dot(vel, track_vector) / track_magnitude if track_magnitude > 1e-6 else 0.0
        print("hi",unrolled_s, d_val, vs_val)
        return unrolled_s, d_val, vs_val

    def _frenet_to_cartesian(self, s, d):
        s_mod = s % self.track_length
        idx = np.searchsorted(self.s_raceline, s_mod, side='right') - 1
        idx_next = (idx + 1) % len(self.s_raceline)
        p1 = self.race_line_waypoints[idx, 1:3]
        p2 = self.race_line_waypoints[idx_next, 1:3]
        s1 = self.s_raceline[idx]
        s2 = self.s_raceline[idx_next]
        if s2 < s1: s2 += self.track_length
        if (s2 - s1) < 1e-6:
            on_raceline = p1
        else:
            t = (s_mod - s1) / (s2 - s1)
            on_raceline = p1 + t * (p2 - p1)
        track_vector = p2 - p1
        normal_vector = np.array([-track_vector[1], track_vector[0]])
        normal_vector /= np.linalg.norm(normal_vector)
        return on_raceline + d * normal_vector

    def _predict_opponent_vs(self, s_query):
        if not self.gpr_vs_model: return np.zeros_like(s_query)
        return self.gpr_vs_model.predict(np.array(s_query).reshape(-1, 1))

    def _predict_opponent_d(self, s_query):
        if not self.gpr_d_model: return np.zeros_like(s_query)
        return self.gpr_d_model.predict(np.array(s_query).reshape(-1, 1))

    def _get_track_boundaries_from_scan(self, ego_state, s_ego_points):
        """
        NEW: Processes LIDAR scan to find dynamic track boundaries in Frenet frame.
        """
        scan = ego_state['scan']
        ego_pos = np.array([ego_state['x'], ego_state['y']])
        ego_theta = ego_state['theta']

        # Assuming a 1080-point scan over 270 degrees (-135 to +135 deg)
        angles = np.linspace(-2.356, 2.356, len(scan))
        
        # Convert polar LIDAR points to Cartesian in vehicle frame
        points_vehicle_frame = np.array([
            scan * np.cos(angles),
            scan * np.sin(angles)
        ])

        # Transformation matrix from vehicle to global frame
        rot_matrix = np.array([
            [np.cos(ego_theta), -np.sin(ego_theta)],
            [np.sin(ego_theta), np.cos(ego_theta)]
        ])
        
        # Transform points to global frame
        points_global_frame = rot_matrix @ points_vehicle_frame + ego_pos[:, np.newaxis]

        # Convert global boundary points to Frenet frame
        s_boundaries, d_boundaries = [], []
        for i in range(points_global_frame.shape[1]):
            point = points_global_frame[:, i]
            # Dummy state for conversion
            dummy_state = {'x': point[0], 'y': point[1], 'vx': 0, 'vy': 0, 'lap_count': ego_state['lap_count']}
            s, d, _ = self._get_frenet_state(dummy_state)
            s_boundaries.append(s)
            d_boundaries.append(d)
        
        s_boundaries = np.array(s_boundaries)
        d_boundaries = np.array(d_boundaries)

        # For each point in our planned path, find the corresponding track boundaries
        delta_l, delta_r = [], []
        for s_point in s_ego_points:
            # Find scan points within a small longitudinal window around the path point
            relevant_indices = np.where(np.abs(s_boundaries - s_point) < 1.0) # 1.0m window
            relevant_d = d_boundaries[relevant_indices]
            
            if len(relevant_d) > 0:
                # Left boundary is the max positive d, right is the min negative d
                d_l = np.max(relevant_d[relevant_d > 0], initial=0.8) # Default if no points found
                d_r = np.min(relevant_d[relevant_d < 0], initial=-0.8)
                delta_l.append(d_l)
                delta_r.append(d_r)
            else:
                # Use default fixed boundaries if no scan points are nearby
                delta_l.append(0.8)
                delta_r.append(-0.8)

        return np.array(delta_r), np.array(delta_l)

    # --------------------------------------------------------------------------
    ## Data Processing & Modeling
    # --------------------------------------------------------------------------

    def _process_opponent_history(self):
        if not self.state_history: return []
        latest_state = self.state_history[-1]
        unrolled_s, _, _ = self._get_frenet_state(latest_state)
        new_detection = OpponentDetection(s=unrolled_s, state=latest_state, time_idx=len(self.state_history)-1)
        bin_index = int((unrolled_s % self.track_length) / self.delta_s)
        self.binned_detections[bin_index] = new_detection
        return sorted(list(self.binned_detections.values()), key=lambda x: x.s)

    def _update_gpr_models(self):
        sorted_detection_list = self._process_opponent_history()
        if len(sorted_detection_list) < 10: return
        s_values, d_values, vs_values = [], [], []
        for detection in sorted_detection_list:
            s, d, vs = self._get_frenet_state(detection.state)
            s_values.append(s); d_values.append(d); vs_values.append(vs)
        X_train = np.array(s_values).reshape(-1, 1)
        y_train_d, y_train_vs = np.array(d_values), np.array(vs_values)
        kernel_d = ConstantKernel(1.0) * Matern(length_scale=5.0, nu=1.5) + WhiteKernel(noise_level=0.1)
        kernel_vs = ConstantKernel(1.0) * RBF(length_scale=5.0) + WhiteKernel(noise_level=0.1)
        self.gpr_d_model = GaussianProcessRegressor(kernel=kernel_d, n_restarts_optimizer=10).fit(X_train, y_train_d)
        self.gpr_vs_model = GaussianProcessRegressor(kernel=kernel_vs, n_restarts_optimizer=10).fit(X_train, y_train_vs)
        print(f"Frame {self.frame_count}: GPR models re-fitted.")

    # --------------------------------------------------------------------------
    ## Collision, Evasion, and Control Generation
    # --------------------------------------------------------------------------

    def _convert_path_to_controls(self, d_ego_opt, s_ego_points):
        ds = np.diff(s_ego_points)
        d_dot = np.diff(d_ego_opt) / ds
        if len(d_dot) < 2:
            return np.zeros_like(s_ego_points), self._predict_opponent_vs(s_ego_points)
        d_ddot = np.diff(d_dot) / ds[1:]
        kappa = d_ddot / (1 + d_dot[1:]**2)**(3/2)
        steering_angles = np.arctan(self.wheelbase * kappa)
        steering_angles = np.pad(steering_angles, (2, 0), mode='edge')
        v_opp = self._predict_opponent_vs(s_ego_points)
        speeds = v_opp + self.overtake_speed_increment
        return steering_angles, speeds

    def collision_prediction(self, s_ego0, v_ego0, a_ego0, s_opp0, delta=0.75, T_N=1000):
        c_start, c_end = None, None
        B = False
        s_ego, v_ego, s_opp = s_ego0, v_ego0, s_opp0
        for _ in range(T_N):
            v_opp = self._predict_opponent_vs(s_opp)
            s_ego += v_ego * 0.01 + 0.5 * a_ego0 * 0.01**2
            v_ego += a_ego0 * 0.01
            s_opp += v_opp * 0.01
            if abs(s_opp - s_ego) < delta and not B:
                c_start, B = s_ego, True
            elif abs(s_opp - s_ego) > delta and B:
                c_end = s_ego; break
        return c_start, c_end

    def compute_evasion_trajectory(self, c_start, c_end, d_current, ego_state):
        N = 20
        s_ego_points = np.linspace(c_start, c_end, N + 1)
        
        # UPDATED: Get boundaries from LIDAR instead of using fixed values
        delta_r, delta_l = self._get_track_boundaries_from_scan(ego_state, s_ego_points)
        
        d_opp = self._predict_opponent_d(s_ego_points)
        def cost(d_ego):
            ds = np.diff(s_ego_points)
            dd_ds2 = np.diff(np.diff(d_ego) / ds) / ds[:-1]
            return 1.0*np.sum(d_ego**2) + 0.1*np.sum(dd_ds2**2) + 0.5*(d_ego[1] - d_ego[0])**2
        
        cons = [{'type': 'ineq', 'fun': lambda d_ego: np.abs(d_ego - d_opp) - 0.4},
                {'type': 'eq', 'fun': lambda d_ego: d_ego[-1]}]
        
        d_ego_init = np.zeros(N+1)
        d_ego_init[0] = d_current
        bounds = [(r, l) for r, l in zip(delta_r, delta_l)]
        
        res = minimize(cost, d_ego_init, method='SLSQP', bounds=bounds, constraints=cons, options={'disp': False})
        
        if res.success:
            return s_ego_points, res.x
        else:
            print(f"Optimization failed: {res.message}"); return s_ego_points, None

    # --------------------------------------------------------------------------
    ## Main Planner & Renderer
    # --------------------------------------------------------------------------

    def plan(self, ego_state, agent_state):
        self.frame_count += 1
        self.state_history.append(agent_state)
        ego_position = np.array([ego_state['x'], ego_state['y']])

        if self.frame_count % 50 == 0:
            self._update_gpr_models()

        if self.gpr_d_model and self.gpr_vs_model:
            print("gpr_d_model and grp_vs_model exist")
            s_ego, d_ego, vs_ego = self._get_frenet_state(ego_state)
            s_opp, _, _ = self._get_frenet_state(agent_state)
            c_start, c_end = self.collision_prediction(s_ego, vs_ego, 0.1, s_opp)

            if c_start is not None and c_end is not None and c_end > c_start:
                print(f"Predicted RoC: s=[{c_start:.2f}, {c_end:.2f}]")
                # Pass ego_state to use its LIDAR scan for boundary detection
                s_path, d_path = self.compute_evasion_trajectory(c_start, c_end, d_ego, ego_state)
                
                if d_path is not None:
                    self.evasive_path = np.vstack([s_path, d_path]).T
                    steering_angles, speeds = self._convert_path_to_controls(d_path, s_path)
                    
                    # NEW: Save the generated path to a CSV file once
                    if not self.maneuver_saved:
                        output_df = pd.DataFrame({"s_ego": s_path, "steering_angle": steering_angles, "speed": speeds})
                        output_df.to_csv("overtake_path.csv", index=False)
                        print("Saved overtake path to overtake_path.csv")
                        self.maneuver_saved = True

                    path_cartesian = np.array([self._frenet_to_cartesian(s, d) for s, d in self.evasive_path])
                    _, _, _, lookahead_idx = first_point_on_trajectory_intersecting_circle(ego_position, self.lookahead_distance, path_cartesian, 0, return_ind=True)
                    
                    if lookahead_idx is not None:
                        return speeds[lookahead_idx], steering_angles[lookahead_idx]
            else:
                self.maneuver_saved = False # Reset flag if no collision is predicted
        
        # Default behavior: Pure Pursuit on the raceline
        waypoints = self.race_line_waypoints[:, 1:3]
        _, _, t, i = nearest_point_on_trajectory(ego_position, waypoints)
        lookahead_point, _, _ = first_point_on_trajectory_intersecting_circle(ego_position, self.lookahead_distance, waypoints, i + t, wrap=True)
        
        if lookahead_point is not None:
            speed_idx = np.searchsorted(self.s_raceline, self.s_raceline[i] % self.track_length)
            target_speed = self.race_line_waypoints[speed_idx, self.conf.wpt_vind]
            lookahead_full = np.array([lookahead_point[0], lookahead_point[1], target_speed])
            speed, steer = get_actuation(ego_state['theta'], lookahead_full, ego_position, self.lookahead_distance, self.wheelbase)
            return speed * self.vgain, steer*3.5
        return 0.0, 0.0 # Failsafe

    def render_waypoints(self, e):
        # ... (Rendering code remains the same)
        pass
