import numpy as np
from scipy.optimize import minimize
import pandas as pd

def load_opponent_data(csv_path="output2.csv"):
    df = pd.read_csv(csv_path)
    s_vals = df["s"].values
    d_vals = df["d"].values
    vs_vals = df["vs"].values
    return s_vals, d_vals, vs_vals

def sample_v_opp(s_vals, vs_vals, s_query):
    return np.interp(s_query, s_vals, vs_vals, left=vs_vals[0], right=vs_vals[-1])

def sample_d_opp(s_vals, d_vals, s_query):
    return np.interp(s_query, s_vals, d_vals, left=d_vals[0], right=d_vals[-1])

def collision_prediction(s_vals, vs_vals, s_ego0, v_ego0, a_ego0, s_opp0,
                         delta_t=0.01, delta=0.5, T_N=1000):
    B = False
    c_start = None
    c_end = None
    s_ego = s_ego0
    v_ego = v_ego0
    s_opp = s_opp0
    a_ego = a_ego0

    for i in range(T_N):
        v_opp = sample_v_opp(s_vals, vs_vals, s_opp)
        s_ego_new = s_ego + v_ego * delta_t + 0.5 * a_ego * delta_t**2
        s_opp_new = s_opp + v_opp * delta_t
        v_ego_new = v_ego + a_ego * delta_t

        s_ego, v_ego, s_opp = s_ego_new, v_ego_new, s_opp_new

        if i % 100 == 0:
            print(f"Step {i}: s_ego={s_ego:.3f}, s_opp={s_opp:.3f}, dist={abs(s_opp - s_ego):.3f}, v_opp={v_opp:.3f}")

        if abs(s_opp - s_ego) < delta and not B:
            c_start = s_ego
            B = True
        elif abs(s_opp - s_ego) > delta and B:
            c_end = s_ego
            break

    return c_start, c_end

def compute_evasion_trajectory(s_vals, d_vals, c_start, c_end, d_current,
                               s_ego_points, global_kappa, delta_l, delta_r,
                               delta_min=0.3, kappa_max=20.0,
                               Q_d=1.0, Q_ds=0.1, Q_d_delta=0.5,
                               delta_t=0.01):
    N = len(s_ego_points) - 1
    if N < 2:
        return np.zeros(N+1)

    d_opp = sample_d_opp(s_vals, d_vals, s_ego_points)
    print("d_opp in RoC:", d_opp)

    def cost(d_ego):
        d_ego = d_ego.reshape(-1)
        term1 = Q_d * np.sum(d_ego**2)
        ds = np.diff(s_ego_points)
        dd_ds2 = np.diff(np.diff(d_ego) / ds) / ds[1:]
        term2 = Q_ds * np.sum(dd_ds2**2)
        delta_d = d_ego[1] - d_ego[0]
        term3 = Q_d_delta * delta_d**2
        return term1 + term2 + term3

    def safe_dist_constr(d_ego):
        dist = np.abs(d_ego - d_opp.flatten()) - delta_min
        return dist

    def curvature_constr(d_ego):
        d_dot = np.diff(d_ego) / np.diff(s_ego_points)
        d_ddot = np.diff(d_dot) / np.diff(s_ego_points)[1:]
        s_dot = np.ones_like(d_ego)[:-2]
        s_ddot = np.zeros_like(d_ego)[:-2]
        epsilon = 1e-6
        kappa_frenet = (s_dot * d_ddot - d_dot[1:] * s_ddot) / (s_dot**2 + d_dot[1:]**2 + epsilon)**(3/2)
        kappa_total = np.abs(kappa_frenet + global_kappa[:-2])
        return kappa_max - kappa_total

    def track_bound_constr(d_ego):
        return np.concatenate((d_ego - delta_r, delta_l - d_ego))

    def terminal_constr(d_ego):
        return np.array([d_ego[-1]])

    d_opp = sample_d_opp(s_vals, d_vals, s_ego_points)
    d_ego_init = d_opp + delta_min * np.sign(-d_opp)
    d_ego_init = np.clip(d_ego_init, delta_r, delta_l)
    d_ego_init[0] = d_current
    d_ego_init[-1] = 0.0
    print("Initial d_ego:", d_ego_init)

    bounds = [(delta_r[i], delta_l[i]) for i in range(N+1)]

    cons = [
        {'type': 'ineq', 'fun': safe_dist_constr},
        {'type': 'ineq', 'fun': curvature_constr},
        {'type': 'ineq', 'fun': track_bound_constr},
        {'type': 'eq', 'fun': terminal_constr, 'value': np.array([0.0])}
    ]

    res = minimize(cost, d_ego_init, method='SLSQP',
                   bounds=bounds, constraints=cons, options={'maxiter': 500, 'disp': True})
    if res.success:
        return res.x
    else:
        print("Optimization failed:", res.message)
        return d_ego_init

def main():
    s_vals, d_vals, vs_vals = load_opponent_data("output2.csv")

    s_ego0 = 0.0
    v_ego0 = 5.0
    a_ego0 = 0.1
    s_opp0 = 3.0

    c_start, c_end = collision_prediction(s_vals, vs_vals, s_ego0, v_ego0, a_ego0, s_opp0)
    print(f"Predicted RoC: c_start={c_start}, c_end={c_end}")

    if c_start is not None and c_end is not None:
        N = 20
        s_ego_points = np.linspace(c_start, c_end, N+1)
        global_kappa = np.zeros(N+1)
        delta_l = np.ones(N+1) * 2.0
        delta_r = np.ones(N+1) * -2.0
        d_current = 0.0

        d_ego_opt = compute_evasion_trajectory(
            s_vals, d_vals, c_start, c_end, d_current,
            s_ego_points, global_kappa, delta_l, delta_r
        )
        print("Optimized d_ego:", d_ego_opt)
    else:
        print("No collision predicted, no evasion trajectory needed.")

if __name__ == "__main__":
    main()