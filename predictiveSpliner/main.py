import time
from f110_gym.envs.base_classes import Integrator
import yaml
import gym
import numpy as np
from argparse import Namespace
import pandas as pd
import pyglet

# Import your planners
# Make sure these files are in the same directory
from pure_pursuit_planner import PurePursuitPlanner
from predictive_spliner_planner import PredictiveSpliner


def main():
    """
    Main entry point for the simulation.
    """
    
    # Load configuration from a YAML file.
    with open('config_example_map.yaml') as file:
        conf_dict = yaml.load(file, Loader=yaml.FullLoader)
    conf = Namespace(**conf_dict)

    # Load centerline data from CSV for plotting
    try:
        centerline_df = pd.read_csv('centerline.csv')
        centerline_points = centerline_df[['x', 'y']].values 
    except FileNotFoundError:
        centerline_points = None

    # Initialize the two planners with the car's wheelbase.
    computer_planner = PurePursuitPlanner(conf, (0.17145 + 0.15875))
    ego_spliner = PredictiveSpliner(conf, (0.17145 + 0.15875))

    def render_callback(env_renderer):
        e = env_renderer
        # camera follows car
        idx_followed = 0
        x = e.cars[idx_followed].vertices[::2]
        y = e.cars[idx_followed].vertices[1::2]
        e.left, e.right, e.top, e.bottom = min(x)-800, max(x)+800, max(y)+800, min(y)-800
        # Render planners' waypoints
        computer_planner.render_waypoints(env_renderer)
        ego_spliner.render_waypoints(env_renderer)

        # --- Plotting the Racetrack Centerline ---
        # If the centerline data was loaded successfully, plot it
        if centerline_points is not None:
            # Set point size and color
            pyglet.gl.glPointSize(2)
            points = centerline_points
            num_points = len(points)
            
            # Flatten the points array for pyglet
            v = points.flatten()
            
            # Create a color array for the points (red color)
            # Each point needs an (R, G, B) value, so we repeat [255, 0, 0]
            c = [255, 0, 0] * num_points
            
            # Add the points to the pyglet batch for rendering
            # This draws the points on the simulation window
            e.batch.add(num_points,
                        pyglet.gl.GL_POINTS,
                        None,
                        ('v2f/stream', v),
                        ('c3B/stream', c))
        # --- End of Centerline Plotting ---


    # Create the two-agent environment.
    env = gym.make('f110_gym:f110-v0', map=conf.map_path, map_ext=conf.map_ext, num_agents=2, timestep=0.01, integrator=Integrator.RK4, ego_idx=1)
    env.add_render_callback(render_callback)
    
    # Set the initial poses for both cars.
    # Agent 0: computer-controlled car, Agent 1: ego car.
    initial_poses = np.array([[conf.sx, conf.sy, conf.stheta], [conf.sx - 1.0, conf.sy-3, conf.stheta]])
    obs, _, done, info = env.reset(initial_poses)


    env.render()
    
    start_time = time.time()
    
    lap_times = []
    
    while not done:
        # Get ground truth state data for both cars from the observation dictionary.
        ego_state = {
            'x': obs['poses_x'][1], 'y': obs['poses_y'][1], 'theta': obs['poses_theta'][1],
            'vx': obs['linear_vels_x'][1], 'vy': obs['linear_vels_y'][1], 'scan': obs['scans'][1], 'lap_count' : obs['lap_counts'][1]
        }
        
        agent_state = {
            'x': obs['poses_x'][0], 'y': obs['poses_y'][0], 'theta': obs['poses_theta'][0],
            'vx': obs['linear_vels_x'][0], 'vy': obs['linear_vels_y'][0], 'scan': obs['scans'][0], 'lap_count' : obs['lap_counts'][0]
        }
        # Plan actions for the computer-controlled agent.
        comp_speed, comp_steer = computer_planner.plan(agent_state['x'], agent_state['y'], agent_state['theta'], 0.8, 1.375)
        
        # Plan actions for the ego car using your spliner.
        ego_speed, ego_steer = ego_spliner.plan(ego_state, agent_state, 0.8, 1.375)
        
        # Combine actions for both cars.
        actions = np.array([[comp_steer, comp_speed], [ego_steer, ego_speed]])
        
        # Step the simulation forward.
        obs, _, done, info = env.step(actions)
        
        env.render(mode='human')
        
    print(f"Simulation finished in {time.time() - start_time:.2f} seconds.")

if __name__ == '__main__':
    main()
