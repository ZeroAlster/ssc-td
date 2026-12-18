import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt



try:

    import gymnasium as gym

except ImportError:

    import gym





# ============================================================

# Environment utilities

# ============================================================

# class FourierBasis:

#     def __init__(

#         self,

#         low,

#         high,

#         order=3,

#         normalize=True,

#         coefficient_mode="full",

#     ):

#         """

#         Fourier basis for continuous observations.



#         Normalizes observation to [0, 1]^d, then uses



#             phi_c(s) = cos(pi * c^T s_normalized)



#         coefficient_mode:

#             "full":

#                 c_i in {0, ..., order} for every dimension.

#                 Dimension = (order + 1)^d.



#             "total_order":

#                 c_i in {0, ..., order}, but sum_i c_i <= order.

#                 Much smaller for high-dimensional Acrobot.

#         """



#         import itertools



#         self.low = np.asarray(low, dtype=float)

#         self.high = np.asarray(high, dtype=float)

#         self.order = int(order)

#         self.normalize = bool(normalize)

#         self.coefficient_mode = coefficient_mode



#         self.range = self.high - self.low

#         self.range = np.where(self.range > 0.0, self.range, 1.0)



#         obs_dim = len(self.low)



#         coeffs = []



#         for c in itertools.product(range(self.order + 1), repeat=obs_dim):

#             c = np.asarray(c, dtype=float)



#             if coefficient_mode == "full":

#                 coeffs.append(c)



#             elif coefficient_mode == "total_order":

#                 if np.sum(c) <= self.order:

#                     coeffs.append(c)



#             else:

#                 raise ValueError(f"Unknown coefficient_mode: {coefficient_mode}")



#         self.coeffs = np.asarray(coeffs, dtype=float)

#         self.dim = self.coeffs.shape[0]



#     def encode(self, obs):

#         """

#         Returns dense Fourier feature vector.

#         """



#         obs = np.asarray(obs, dtype=float)

#         obs = np.clip(obs, self.low, self.high)



#         obs_norm = (obs - self.low) / self.range

#         obs_norm = np.clip(obs_norm, 0.0, 1.0)



#         phi = np.cos(np.pi * (self.coeffs @ obs_norm))



#         if self.normalize:

#             phi = phi / np.sqrt(self.dim)



#         return phi.astype(float)



def signed_log2_transform(y):

    y = np.asarray(y, dtype=float)

    return np.sign(y) * np.log2(1.0 + np.abs(y))





def set_signed_log2_ticks(ax, raw_ticks):

    """

    Axis uses transformed coordinates sign(y) log2(1 + |y|),

    but tick labels show the original raw coefficient values.

    """

    raw_ticks = np.asarray(raw_ticks, dtype=float)

    tick_positions = signed_log2_transform(raw_ticks)



    labels = []

    for v in raw_ticks:

        if abs(v) < 1e-12:

            labels.append("0")

        elif float(v).is_integer():

            labels.append(str(int(v)))

        else:

            labels.append(f"{v:g}")



    ax.set_yticks(tick_positions)

    ax.set_yticklabels(labels)



def reset_env(env, seed=0):

    try:

        out = env.reset(seed=seed)

    except TypeError:

        env.seed(seed)

        out = env.reset()



    if isinstance(out, tuple):

        return np.asarray(out[0], dtype=float)



    return np.asarray(out, dtype=float)





def step_env(env, action):

    out = env.step(action)



    if len(out) == 5:

        obs, reward, terminated, truncated, info = out

        done = terminated or truncated

    else:

        obs, reward, done, info = out



    return np.asarray(obs, dtype=float), float(reward), bool(done), info





def current_observation(env):

    """

    Read observation after manually setting env.unwrapped.state.

    Works for MountainCar and Acrobot.

    """

    uenv = env.unwrapped



    if hasattr(uenv, "_get_obs"):

        return np.asarray(uenv._get_obs(), dtype=float)



    if hasattr(uenv, "_get_ob"):

        return np.asarray(uenv._get_ob(), dtype=float)



    return np.asarray(uenv.state, dtype=float)





def set_initial_state(env, init_state):

    env.unwrapped.state = np.asarray(init_state, dtype=float)

    return current_observation(env)





def observation_bounds(env_id, env):

    """

    Bounds used for tile coding.

    """

    low = np.asarray(env.observation_space.low, dtype=float)

    high = np.asarray(env.observation_space.high, dtype=float)



    # Safety for Acrobot.

    if "Acrobot" in env_id:

        low = np.array([-1.0, -1.0, -1.0, -1.0, -4.0 * np.pi, -9.0 * np.pi])

        high = np.array([1.0, 1.0, 1.0, 1.0, 4.0 * np.pi, 9.0 * np.pi])



    # Replace any infinities if present.

    low = np.where(np.isfinite(low), low, -1.0)

    high = np.where(np.isfinite(high), high, 1.0)



    return low, high





# ============================================================

# Fixed deterministic policies

# ============================================================



def mountain_car_velocity_policy(obs):

    """

    Sutton-Barto style hand-coded MountainCar policy:

    accelerate in direction of current velocity.



    MountainCar actions:

        0 = push left

        1 = no push

        2 = push right

    """

    position, velocity = obs



    if velocity >= 0.0:

        return 2

    else:

        return 0





def acrobot_energy_policy(obs):



    """

    Simple deterministic energy-style swing-up controller.



    Acrobot observation:

        [cos(theta1), sin(theta1), cos(theta2), sin(theta2), dtheta1, dtheta2]



    Acrobot actions:

        0 = negative torque

        1 = zero torque

        2 = positive torque



    This is only a fixed programmatic policy for producing a deterministic

    prediction problem. Replace this with Arsalan's exact controller if needed.



    """

    c1, s1, c2, s2, dtheta1, dtheta2 = obs



    theta1 = np.arctan2(s1, c1)

    theta2 = np.arctan2(s2, c2)



    # Tip height proxy used by Acrobot.

    height = -np.cos(theta1) - np.cos(theta1 + theta2)



    # Crude kinetic energy proxy.

    kinetic = 0.5 * (dtheta1 ** 2 + dtheta2 ** 2)



    energy = height + kinetic



    # Target near successful swing-up height.

    target_energy = 1.0



    swing_direction = dtheta1 + dtheta2

    if abs(swing_direction) < 1e-8:

        swing_direction = 1.0



    u = (target_energy - energy) * swing_direction



    if u >= 0.0:

        return 2

    else:

        return 0





# ============================================================

# Sparse tile coder

# ============================================================



class TileCoder:

    def __init__(

        self,

        low,

        high,

        num_tilings=8,

        tiles_per_dim=8,

        normalize=True,

    ):

        self.low = np.asarray(low, dtype=float)

        self.high = np.asarray(high, dtype=float)

        self.obs_dim = len(self.low)

        self.num_tilings = int(num_tilings)

        self.normalize = bool(normalize)



        if np.isscalar(tiles_per_dim):

            self.tiles_per_dim = np.full(self.obs_dim, int(tiles_per_dim), dtype=int)

        else:

            self.tiles_per_dim = np.asarray(tiles_per_dim, dtype=int)



        assert len(self.tiles_per_dim) == self.obs_dim



        self.tiles_per_tiling = int(np.prod(self.tiles_per_dim))

        self.dim = self.num_tilings * self.tiles_per_tiling



        self.range = self.high - self.low

        self.range = np.where(self.range > 0.0, self.range, 1.0)



        self.tile_width = self.range / self.tiles_per_dim



    def encode(self, obs):

        """

        Returns sparse feature representation:

            indices: active coordinates

            values: active values



        With normalize=True, ||x||^2 = 1.

        """

        obs = np.asarray(obs, dtype=float)

        obs = np.clip(obs, self.low, self.high)



        active_indices = []



        for tiling in range(self.num_tilings):

            offset_fraction = tiling / self.num_tilings

            shifted_obs = obs + offset_fraction * self.tile_width



            scaled = (shifted_obs - self.low) / self.range

            coords = np.floor(scaled * self.tiles_per_dim).astype(int)

            coords = np.clip(coords, 0, self.tiles_per_dim - 1)



            flat_index = np.ravel_multi_index(

                tuple(coords),

                tuple(self.tiles_per_dim),

            )



            active_indices.append(tiling * self.tiles_per_tiling + flat_index)



        active_indices = np.asarray(active_indices, dtype=np.int64)



        values = np.ones(self.num_tilings, dtype=float)



        if self.normalize:

            values = values / np.sqrt(self.num_tilings)



        return active_indices, values





def feature_value(w, feature):

    indices, values = feature

    return float(np.dot(w[indices], values))





def feature_update(w, feature, scalar):

    indices, values = feature

    w[indices] += scalar * values





def feature_dot(feature_a, feature_b):

    ia, va = feature_a

    ib, vb = feature_b



    common, pos_a, pos_b = np.intersect1d(

        ia,

        ib,

        assume_unique=True,

        return_indices=True,

    )



    if len(common) == 0:

        return 0.0



    return float(np.dot(va[pos_a], vb[pos_b]))





def feature_norm_sq(feature):

    indices, values = feature

    return float(np.dot(values, values))





# ============================================================

# Trajectory and true returns

# ============================================================



def collect_fixed_trajectory(

    env_id,

    policy_fn,

    seed=0,

    init_state=None,

    max_steps=None,

):

    env = gym.make(env_id)



    if max_steps is None:

        if env.spec is not None and env.spec.max_episode_steps is not None:

            max_steps = env.spec.max_episode_steps

        else:

            max_steps = 500



    low, high = observation_bounds(env_id, env)



    obs = reset_env(env, seed=seed)



    if init_state is not None:

        obs = set_initial_state(env, init_state)



    states = []

    actions = []

    rewards = []

    next_states = []

    dones = []



    for _ in range(max_steps):



        action = int(policy_fn(obs))



        next_obs, reward, done, info = step_env(env, action)



        states.append(np.asarray(obs, dtype=float))

        actions.append(action)

        rewards.append(float(reward))

        next_states.append(np.asarray(next_obs, dtype=float))

        dones.append(bool(done))



        obs = next_obs



        if done:

            break



    env.close()



    return {

        "env_id": env_id,

        "states": np.asarray(states, dtype=float),

        "actions": np.asarray(actions, dtype=int),

        "rewards": np.asarray(rewards, dtype=float),

        "next_states": np.asarray(next_states, dtype=float),

        "dones": np.asarray(dones, dtype=bool),

        "obs_low": low,

        "obs_high": high,

    }





def discounted_returns(rewards, dones, gamma):

    """

    Computes finite deterministic returns along the observed trajectory.



    If the final transition is terminal or truncated, bootstrap value is zero.

    """

    T = len(rewards)

    G = np.zeros(T + 1)



    for t in reversed(range(T)):

        if dones[t]:

            G[t] = rewards[t]

        else:

            G[t] = rewards[t] + gamma * G[t + 1]



    return G



def transform_observation(obs, env_id, feature_transform="raw"):

    """

    Optional transformation before tile coding.



    raw:

        original Gym observation.



    angle_velocity:

        Acrobot only:

        [theta1, theta2, dtheta1, dtheta2]

    """



    obs = np.asarray(obs, dtype=float)



    if feature_transform == "raw":

        return obs



    if "Acrobot" not in env_id:

        raise ValueError(

            f"feature_transform={feature_transform} is only implemented for Acrobot"

        )



    c1, s1, c2, s2, dtheta1, dtheta2 = obs



    theta1 = np.arctan2(s1, c1)

    theta2 = np.arctan2(s2, c2)



    if feature_transform == "angle_velocity":

        return np.array(

            [theta1, theta2, dtheta1, dtheta2],

            dtype=float,

        )



    raise ValueError(f"Unknown feature_transform: {feature_transform}")





def transformed_observation_bounds(env_id, traj, feature_transform="raw"):

    """

    Bounds after optional observation transformation.

    """



    if feature_transform == "raw":

        return traj["obs_low"], traj["obs_high"]



    if "Acrobot" not in env_id:

        raise ValueError(

            f"feature_transform={feature_transform} is only implemented for Acrobot"

        )



    if feature_transform == "angle_velocity":

        low = np.array([

            -np.pi,

            -np.pi,

            -4.0 * np.pi,

            -9.0 * np.pi,

        ])



        high = np.array([

            np.pi,

            np.pi,

            4.0 * np.pi,

            9.0 * np.pi,

        ])



        return low, high



    raise ValueError(f"Unknown feature_transform: {feature_transform}")



def featurize_trajectory(traj, tile_coder, feature_transform="raw"):

    states = traj["states"]

    next_states = traj["next_states"]

    env_id = traj["env_id"]



    features = [

        tile_coder.encode(

            transform_observation(s, env_id, feature_transform)

        )

        for s in states

    ]



    next_features = [

        tile_coder.encode(

            transform_observation(sp, env_id, feature_transform)

        )

        for sp in next_states

    ]



    return features, next_features



# ============================================================

# Successor-error reinforcement metrics

# ============================================================

def td_epsilon_from_errors(t, value_errors, dones, gamma):

    """

    TD update scalar written using value errors.



    If transition t is nonterminal:

        epsilon_t^TD = delta_t = gamma e_{t+1} - e_t



    If transition t is terminal:

        epsilon_t^TD = delta_t = -e_t

    """



    if dones[t]:

        return -value_errors[t]



    return gamma * value_errors[t + 1] - value_errors[t]





def mc_epsilon_from_errors(t, value_errors):

    """

    Monte Carlo update scalar:



        epsilon_t^MC = G_t - V_w(s_t) = -e_t

    """



    return -value_errors[t]





def compute_successor_error_metrics(

    w,

    features,

    next_features,

    returns,

    rewards,

    dones,

    gamma,

    initial_rmse,

    eps=1e-12,

):

    """

    New Section 6.1 metrics.



    Computes:



        C_succ^TD

        C_rein

        C_transfer

        C_pre^TD

        C_succ^MC



    with the new denominator:



        D_succ^TD = - E[ ||x_{s+}||^2 e(s+) epsilon_{s+}^TD ]



    rather than the old denominator E[||x_{s+}||^2 e(s+)^2].



    Positive C_succ means the update at s increases successor squared error.

    Negative C_pre means the update at s helps the predecessor.

    """



    T = len(rewards)



    values = np.array([feature_value(w, f) for f in features], dtype=float)

    true_values = returns[:T]



    value_errors = values - true_values



    rmse = float(np.sqrt(np.mean(value_errors ** 2)))

    normalized_rmse = rmse / (initial_rmse + eps)



    # Use three consecutive time steps, t-1, t, and t+1.

    # Therefore use t = 1, ..., T-2.

    # Also require s_t -> s_{t+1} nonterminal for successor shift.

    valid_indices = []



    for t in range(1, T - 1):

        if not dones[t]:

            valid_indices.append(t)



    valid_indices = np.asarray(valid_indices, dtype=int)



    if len(valid_indices) == 0:

        return {

            "C_succ_TD": np.nan,

            "C_rein": np.nan,

            "C_transfer": np.nan,

            "C_pre_TD": np.nan,

            "C_succ_MC": np.nan,

            "D_succ_TD": np.nan,

            "D_pre_TD": np.nan,

            "D_succ_MC": np.nan,

            "rmse": rmse,

            "normalized_rmse": normalized_rmse,

            "avg_overlap": np.nan,

            "avg_rho": np.nan,

        }



    succ_td_num = []

    rein_num = []

    transfer_num = []



    pre_td_num = []



    succ_mc_num = []



    D_succ_td_terms = []

    D_pre_td_terms = []

    D_succ_mc_terms = []



    overlaps = []

    rhos = []



    for t in valid_indices:

        x_prev = features[t - 1]

        x_t = features[t]

        x_next = next_features[t]



        e_prev = value_errors[t - 1]

        e_t = value_errors[t]

        e_next = value_errors[t + 1]



        eps_t_td = td_epsilon_from_errors(

            t=t,

            value_errors=value_errors,

            dones=dones,

            gamma=gamma,

        )



        eps_next_td = td_epsilon_from_errors(

            t=t + 1,

            value_errors=value_errors,

            dones=dones,

            gamma=gamma,

        )



        eps_prev_td = td_epsilon_from_errors(

            t=t - 1,

            value_errors=value_errors,

            dones=dones,

            gamma=gamma,

        )



        eps_t_mc = mc_epsilon_from_errors(

            t=t,

            value_errors=value_errors,

        )



        eps_next_mc = mc_epsilon_from_errors(

            t=t + 1,

            value_errors=value_errors,

        )



        c_succ = feature_dot(x_t, x_next)

        c_pre = feature_dot(x_prev, x_t)



        norm_next_sq = feature_norm_sq(x_next)

        norm_prev_sq = feature_norm_sq(x_prev)



        norm_t_sq = feature_norm_sq(x_t)



        rho = c_succ / (np.sqrt(norm_t_sq * norm_next_sq) + eps)



        # --------------------------------------------------------

        # TD successor measure:

        # C_succ^TD = E[c_s e(s+) eps_s^TD] / D_succ^TD

        # --------------------------------------------------------

        succ_td_num.append(c_succ * e_next * eps_t_td)



        # TD split:

        # eps_s^TD = gamma e(s+) - e(s)

        rein_num.append(gamma * c_succ * (e_next ** 2))

        transfer_num.append(-c_succ * e_t * e_next)



        # D_succ^TD = -E[||x_{s+}||^2 e(s+) eps_{s+}^TD]

        D_succ_td_terms.append(-norm_next_sq * e_next * eps_next_td)



        # --------------------------------------------------------

        # TD predecessor measure:

        # C_pre^TD = E[c_pre e(s-) eps_s^TD] / D_pre^TD

        # --------------------------------------------------------

        pre_td_num.append(c_pre * e_prev * eps_t_td)



        # D_pre^TD = -E[||x_{s-}||^2 e(s-) eps_{s-}^TD]

        D_pre_td_terms.append(-norm_prev_sq * e_prev * eps_prev_td)



        # --------------------------------------------------------

        # MC successor measure:

        # C_succ^MC = E[c_s e(s+) eps_s^MC] / D_succ^MC

        # --------------------------------------------------------

        succ_mc_num.append(c_succ * e_next * eps_t_mc)



        # D_succ^MC = -E[||x_{s+}||^2 e(s+) eps_{s+}^MC]

        #             = E[||x_{s+}||^2 e(s+)^2]

        D_succ_mc_terms.append(-norm_next_sq * e_next * eps_next_mc)



        overlaps.append(c_succ)

        rhos.append(rho)



    succ_td_num = np.asarray(succ_td_num, dtype=float)

    rein_num = np.asarray(rein_num, dtype=float)

    transfer_num = np.asarray(transfer_num, dtype=float)

    pre_td_num = np.asarray(pre_td_num, dtype=float)

    succ_mc_num = np.asarray(succ_mc_num, dtype=float)



    D_succ_td_terms = np.asarray(D_succ_td_terms, dtype=float)

    D_pre_td_terms = np.asarray(D_pre_td_terms, dtype=float)

    D_succ_mc_terms = np.asarray(D_succ_mc_terms, dtype=float)



    D_succ_TD = float(np.mean(D_succ_td_terms))

    D_pre_TD = float(np.mean(D_pre_td_terms))

    D_succ_MC = float(np.mean(D_succ_mc_terms))



    C_succ_TD = float(np.mean(succ_td_num) / (D_succ_TD + eps))

    C_rein = float(np.mean(rein_num) / (D_succ_TD + eps))

    C_transfer = float(np.mean(transfer_num) / (D_succ_TD + eps))



    C_pre_TD = float(np.mean(pre_td_num) / (D_pre_TD + eps))

    C_succ_MC = float(np.mean(succ_mc_num) / (D_succ_MC + eps))



    return {

        "C_succ_TD": C_succ_TD,

        "C_rein": C_rein,

        "C_transfer": C_transfer,

        "C_pre_TD": C_pre_TD,

        "C_succ_MC": C_succ_MC,

        "D_succ_TD": D_succ_TD,

        "D_pre_TD": D_pre_TD,

        "D_succ_MC": D_succ_MC,

        "rmse": rmse,

        "normalized_rmse": normalized_rmse,

        "avg_overlap": float(np.mean(overlaps)),

        "avg_rho": float(np.mean(rhos)),

    }

# ============================================================

# Ordinary TD training on the deterministic trajectory

# ============================================================



# def make_checkpoints(num_sweeps, num_points=100):

#     checkpoints = np.unique(

#         np.round(

#             np.linspace(0, num_sweeps, num_points)

#         ).astype(int)

#     )

#     checkpoints = checkpoints[checkpoints >= 0]

#     return set(checkpoints.tolist())





def make_checkpoints(num_sweeps, num_points=None):

    """

    Record diagnostics after every sweep.



    If num_sweeps = 300, checkpoints are:

        0, 1, 2, ..., 300

    """



    return set(range(num_sweeps + 1))



def train_vanilla_td_and_measure(

    traj,

    gamma=0.99,

    alpha=0.01,

    num_sweeps=1000,

    num_tilings=8,

    tiles_per_dim=8,

    normalize_features=True,

    num_checkpoints=100,

    feature_transform="raw",

):

    """

    Train ordinary TD on one deterministic trajectory and measure

    successor-error reinforcement at checkpoints.

    """



    rewards = traj["rewards"]

    dones = traj["dones"]

    T = len(rewards)

    feature_low, feature_high = transformed_observation_bounds(

        env_id=traj["env_id"],

        traj=traj,

        feature_transform=feature_transform,

    )



    tile_coder = TileCoder(

        low=feature_low,

        high=feature_high,

        num_tilings=num_tilings,

        tiles_per_dim=tiles_per_dim,

        normalize=normalize_features,

    )



    features, next_features = featurize_trajectory(

        traj=traj,

        tile_coder=tile_coder,

        feature_transform=feature_transform,

    )

    returns = discounted_returns(

        rewards=rewards,

        dones=dones,

        gamma=gamma,

    )



    w = np.zeros(tile_coder.dim)



    initial_values = np.array([feature_value(w, f) for f in features])

    initial_errors = initial_values - returns[:T]

    initial_rmse = float(np.sqrt(np.mean(initial_errors ** 2)))



    history = {

        "episode": [],



        "C_succ_TD": [],

        "C_rein": [],

        "C_transfer": [],



        "C_pre_TD": [],

        "C_succ_MC": [],



        "D_succ_TD": [],

        "D_pre_TD": [],

        "D_succ_MC": [],



        "rmse": [],

        "normalized_rmse": [],



        "avg_overlap": [],

        "avg_rho": [],

    }



    checkpoints = make_checkpoints(

        num_sweeps=num_sweeps,

        num_points=num_checkpoints,

    )



    def record(ep):

        metrics = compute_successor_error_metrics(

            w=w,

            features=features,

            next_features=next_features,

            returns=returns,

            rewards=rewards,

            dones=dones,

            gamma=gamma,

            initial_rmse=initial_rmse,

        )



        history["episode"].append(ep)



        for k in [

            "C_succ_TD",

            "C_rein",

            "C_transfer",

            "C_pre_TD",

            "C_succ_MC",

            "D_succ_TD",

            "D_pre_TD",

            "D_succ_MC",

            "rmse",

            "normalized_rmse",

            "avg_overlap",

            "avg_rho",

        ]:

            history[k].append(metrics[k])



    # Record before any TD update.

    record(0)



    for ep in range(1, num_sweeps + 1):



        # One sweep over the deterministic chain.

        for t in range(T):

            x_t = features[t]



            v_t = feature_value(w, x_t)



            if dones[t]:

                target = rewards[t]

            else:

                x_next = next_features[t]

                v_next = feature_value(w, x_next)

                target = rewards[t] + gamma * v_next



            delta_t = target - v_t



            # Vanilla TD update only.

            feature_update(

                w=w,

                feature=x_t,

                scalar=alpha * delta_t,

            )



        if ep in checkpoints:

            record(ep)



    for k in history:

        history[k] = np.asarray(history[k])



    summary = {

        "trajectory_length": T,

        "feature_dim": tile_coder.dim,

        "initial_rmse": initial_rmse,

        "final_rmse": float(history["rmse"][-1]),

        "mean_avg_rho": float(np.nanmean(history["avg_rho"])),

        "mean_avg_overlap": float(np.nanmean(history["avg_overlap"])),

        "total_observed_return": float(returns[0]),"feature_transform": feature_transform,

"tiles_per_dim": tiles_per_dim,

"num_tilings": num_tilings,

    }



    return history, summary





# ============================================================
# Plotting
# ============================================================

def clean_axis(ax, tick_fontsize=16):
    """
    Clean ICLR-style axis:
    - no background grid
    - no top/right box
    - readable ticks
    """
    ax.grid(False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)

    ax.tick_params(
        axis="both",
        which="major",
        labelsize=tick_fontsize,
        width=1.2,
        length=5,
    )
    ax.tick_params(
        axis="both",
        which="minor",
        width=1.0,
        length=3,
    )


def clean_axis_6_1(ax, tick_fontsize=16):
    """
    Clean ICLR-style axis:
    - no background grid
    - no top/right box
    - larger readable ticks
    """
    clean_axis(ax, tick_fontsize=tick_fontsize)


def safe_savefig_6_1(fig, out_dir, filename_stem, dpi=300):
    """
    Windows-safe save. Saves both PNG and PDF.

    If the target file is locked by a PDF viewer or another process,
    saves a timestamped backup instead of crashing.
    """
    from pathlib import Path
    import re
    import time

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    safe_name = re.sub(r'[<>:"/\\|?*]', "_", str(filename_stem))
    safe_name = safe_name.strip().strip(".")

    if safe_name == "":
        safe_name = "figure"

    png_path = out_dir / f"{safe_name}.png"
    pdf_path = out_dir / f"{safe_name}.pdf"

    try:
        fig.savefig(str(png_path), dpi=dpi, bbox_inches="tight")
        print("Saved PNG:", png_path)
    except PermissionError:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        png_path_alt = out_dir / f"{safe_name}_{stamp}.png"
        fig.savefig(str(png_path_alt), dpi=dpi, bbox_inches="tight")
        print("PNG was locked. Saved PNG as:", png_path_alt)

    try:
        fig.savefig(str(pdf_path), bbox_inches="tight")
        print("Saved PDF:", pdf_path)
    except PermissionError:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        pdf_path_alt = out_dir / f"{safe_name}_{stamp}.pdf"
        fig.savefig(str(pdf_path_alt), bbox_inches="tight")
        print("PDF was locked. Saved PDF as:", pdf_path_alt)




def plot_successor_error_results(
    results,
    out_dir="successor_error_reinforcement_plots",
    combined_filename_stem=None,
    show_env_title=False,
):
    """
    Section 6.1 paper plot.

    Panels:
        1. normalized RMSE on a log y-axis
        2. TD successor-error decomposition on a signed-log y-coordinate
        3. TD successor/predecessor/MC comparison on a linear y-axis

    CartPole plots are clipped to x in [0, 400].
    CartPole panel 2 uses raw y-limits [-50, 50].
    CartPole panel 3 uses linear y-limits [-0.5, 0.5].
    """

    import os
    import numpy as np
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)

    # ICLR-style readable fonts.
    plt.rcParams.update({
        "font.size": 16,
        "axes.titlesize": 17,
        "axes.labelsize": 16,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 12,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    env_names = list(results.keys())
    eps_plot = 1e-12

    if combined_filename_stem is None:
        combined_filename_stem = infer_combined_filename_stem(env_names, out_dir)

    def is_cartpole(env_name):
        text = (str(env_name) + " " + str(out_dir)).lower()
        return "cartpole" in text

    def choose_xmax(env_name, x):
        xmax_data = int(np.nanmax(x))
        if is_cartpole(env_name):
            return min(400, xmax_data)
        return xmax_data

    def choose_xtick_step(xmax):
        if xmax >= 800:
            return 200
        if xmax >= 400:
            return 100
        return 50

    # Thicker curves for paper visibility.
    lw_main = 5.0
    lw_secondary = 4.5
    lw_reference = 1.8

    # More square and larger panels.
    fig, axes = plt.subplots(
        nrows=len(env_names),
        ncols=3,
        figsize=(16.2, 5.2 * len(env_names)),
        squeeze=False,
    )

    for row, env_name in enumerate(env_names):
        hist = results[env_name]
        x = np.asarray(hist["episode"], dtype=float)

        xmax = choose_xmax(env_name, x)
        xtick_step = choose_xtick_step(xmax)

        # ========================================================
        # Panel 1: normalized RMSE, log scale
        # ========================================================
        ax = axes[row, 0]

        y_rmse = np.asarray(hist["normalized_rmse"], dtype=float)
        y_rmse = np.maximum(y_rmse, eps_plot)

        ax.plot(
            x,
            y_rmse,
            linewidth=lw_main,
            color="#1f77b4",
            label="Normalized RMSE",
        )

        ax.axhline(
            1.0,
            color="black",
            linestyle=":",
            linewidth=lw_reference,
            zorder=0,
        )

        ax.set_yscale("log")
        ax.tick_params(axis="y", which="minor", labelleft=False)

        if show_env_title and str(env_name).strip() != "":
            ax.set_title(env_name, pad=6)

        ax.set_xlabel("Episode")
        ax.set_ylabel("Normalized RMSE")
        ax.set_xlim(0, xmax)
        ax.set_xticks(np.arange(0, xmax + 1, xtick_step))

        clean_axis_6_1(ax)

        # ========================================================
        # Panel 2: TD decomposition, signed-log y-coordinate
        # ========================================================
        ax = axes[row, 1]

        y_amp = np.asarray(hist["C_rein"], dtype=float)
        y_transfer = np.asarray(hist["C_transfer"], dtype=float)
        y_succ_td = np.asarray(hist["C_succ_TD"], dtype=float)

        ax.plot(
            x,
            signed_log2_transform(y_amp),
            label=r"$C_{\mathrm{amp}}$",
            linewidth=lw_secondary,
            color="#1f77b4",
        )

        ax.plot(
            x,
            signed_log2_transform(y_transfer),
            label=r"$C_{\mathrm{transfer}}$",
            linewidth=lw_secondary,
            color="#ff7f0e",
        )

        ax.plot(
            x,
            signed_log2_transform(y_succ_td),
            label=r"$C_{\mathrm{succ}}^{\mathrm{TD}}$",
            linewidth=lw_main,
            color="#2ca02c",
        )

        ax.axhline(
            0.0,
            color="black",
            linestyle=":",
            linewidth=lw_reference,
            zorder=0,
        )

        ax.set_xlabel("Episode")
        ax.set_ylabel("Successor-error coefficient")
        ax.set_xlim(0, xmax)
        ax.set_xticks(np.arange(0, xmax + 1, xtick_step))

        if is_cartpole(env_name):
            raw_ticks_middle = [-50, -10, 0, 10, 50]
            raw_ylim_middle = (-50, 50)
        else:
            raw_ticks_middle = [-100, -50, -10, 0, 10, 50, 100]
            raw_ylim_middle = (-100, 100)

        set_signed_log2_ticks(
            ax,
            raw_ticks=raw_ticks_middle,
        )
        ax.set_ylim(
            signed_log2_transform(raw_ylim_middle[0]),
            signed_log2_transform(raw_ylim_middle[1]),
        )

        clean_axis_6_1(ax)
        ax.legend(frameon=False, loc="best", handlelength=2.3)

        # ========================================================
        # Panel 3: comparison, linear y-axis
        # ========================================================
        ax = axes[row, 2]

        y_succ_td = np.asarray(hist["C_succ_TD"], dtype=float)
        y_pre_td = np.asarray(hist["C_pre_TD"], dtype=float)
        y_succ_mc = np.asarray(hist["C_succ_MC"], dtype=float)

        ax.plot(
            x,
            y_succ_td,
            label=r"$C_{\mathrm{succ}}^{\mathrm{TD}}$",
            linewidth=lw_main,
            color="#2ca02c",
        )

        ax.plot(
            x,
            y_pre_td,
            label=r"$C_{\mathrm{pre}}^{\mathrm{TD}}$",
            linewidth=lw_secondary,
            color="#d62728",
        )

        ax.plot(
            x,
            y_succ_mc,
            label=r"$C_{\mathrm{succ}}^{\mathrm{MC}}$",
            linewidth=lw_secondary,
            color="#9467bd",
        )

        ax.axhline(
            0.0,
            color="black",
            linestyle=":",
            linewidth=lw_reference,
            zorder=0,
        )

        ax.set_xlabel("Episode")
        ax.set_ylabel("Neighbor-shift coefficient")
        ax.set_xlim(0, xmax)
        ax.set_xticks(np.arange(0, xmax + 1, xtick_step))

        if is_cartpole(env_name):
            ax.set_ylim(-0.5, 0.5)
            ax.set_yticks([-0.5, -0.25, 0.0, 0.25, 0.5])
        else:
            ax.set_ylim(-1.0, 1.0)
            ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])

        clean_axis_6_1(ax)
        ax.legend(frameon=False, loc="upper right", handlelength=2.3)

    fig.tight_layout(w_pad=1.6, h_pad=1.2)

    safe_savefig_6_1(
        fig=fig,
        out_dir=out_dir,
        filename_stem=combined_filename_stem,
        dpi=300,
    )

    plt.close(fig)

    # ============================================================
    # Save individual panels for LaTeX.
    # ============================================================
    for env_name in env_names:
        hist = results[env_name]
        x = np.asarray(hist["episode"], dtype=float)

        env_prefix = (
            str(env_name).lower()
            .replace(" ", "_")
            .replace("-", "_")
            .replace("/", "_")
            .strip("_")
        )

        if env_prefix == "":
            if "cartpole" in str(out_dir).lower():
                env_prefix = "cartpole"
            elif "mountain" in str(out_dir).lower():
                env_prefix = "mountaincar"
            else:
                env_prefix = "environment"

        xmax = choose_xmax(env_name, x)
        xtick_step = choose_xtick_step(xmax)

        # --------------------------------------------------------
        # Separate panel 1: RMSE, log scale
        # --------------------------------------------------------
        fig, ax = plt.subplots(figsize=(5.4, 5.0))

        y_rmse = np.maximum(
            np.asarray(hist["normalized_rmse"], dtype=float),
            eps_plot,
        )

        ax.plot(
            x,
            y_rmse,
            linewidth=lw_main,
            color="#1f77b4",
        )

        ax.axhline(
            1.0,
            color="black",
            linestyle=":",
            linewidth=lw_reference,
            zorder=0,
        )

        ax.set_yscale("log")
        ax.tick_params(axis="y", which="minor", labelleft=False)

        ax.set_xlabel("Episode")
        ax.set_ylabel("Normalized RMSE")
        ax.set_xlim(0, xmax)
        ax.set_xticks(np.arange(0, xmax + 1, xtick_step))

        clean_axis_6_1(ax)
        fig.tight_layout()

        safe_savefig_6_1(
            fig=fig,
            out_dir=out_dir,
            filename_stem=f"{env_prefix}_value_error",
            dpi=300,
        )

        plt.close(fig)

        # --------------------------------------------------------
        # Separate panel 2: decomposition, signed-log y-coordinate
        # --------------------------------------------------------
        fig, ax = plt.subplots(figsize=(5.4, 5.0))

        y_amp = np.asarray(hist["C_rein"], dtype=float)
        y_transfer = np.asarray(hist["C_transfer"], dtype=float)
        y_succ_td = np.asarray(hist["C_succ_TD"], dtype=float)

        ax.plot(
            x,
            signed_log2_transform(y_amp),
            label=r"$C_{\mathrm{amp}}$",
            linewidth=lw_secondary,
            color="#1f77b4",
        )

        ax.plot(
            x,
            signed_log2_transform(y_transfer),
            label=r"$C_{\mathrm{transfer}}$",
            linewidth=lw_secondary,
            color="#ff7f0e",
        )

        ax.plot(
            x,
            signed_log2_transform(y_succ_td),
            label=r"$C_{\mathrm{succ}}^{\mathrm{TD}}$",
            linewidth=lw_main,
            color="#2ca02c",
        )

        ax.axhline(
            0.0,
            color="black",
            linestyle=":",
            linewidth=lw_reference,
            zorder=0,
        )

        ax.set_xlabel("Episode")
        ax.set_ylabel("Successor-error coefficient")
        ax.set_xlim(0, xmax)
        ax.set_xticks(np.arange(0, xmax + 1, xtick_step))

        if is_cartpole(env_name):
            raw_ticks_middle = [-50, -10, 0, 10, 50]
            raw_ylim_middle = (-50, 50)
        else:
            raw_ticks_middle = [-100, -50, -10, 0, 10, 50, 100]
            raw_ylim_middle = (-100, 100)

        set_signed_log2_ticks(
            ax,
            raw_ticks=raw_ticks_middle,
        )
        ax.set_ylim(
            signed_log2_transform(raw_ylim_middle[0]),
            signed_log2_transform(raw_ylim_middle[1]),
        )

        clean_axis_6_1(ax)
        ax.legend(frameon=False, loc="best", handlelength=2.1)

        fig.tight_layout()

        safe_savefig_6_1(
            fig=fig,
            out_dir=out_dir,
            filename_stem=f"{env_prefix}_td_decomposition",
            dpi=300,
        )

        plt.close(fig)

        # --------------------------------------------------------
        # Separate panel 3: comparison, linear y-axis
        # --------------------------------------------------------
        fig, ax = plt.subplots(figsize=(5.4, 5.0))

        y_succ_td = np.asarray(hist["C_succ_TD"], dtype=float)
        y_pre_td = np.asarray(hist["C_pre_TD"], dtype=float)
        y_succ_mc = np.asarray(hist["C_succ_MC"], dtype=float)

        ax.plot(
            x,
            y_succ_td,
            label=r"$C_{\mathrm{succ}}^{\mathrm{TD}}$",
            linewidth=lw_main,
            color="#2ca02c",
        )

        ax.plot(
            x,
            y_pre_td,
            label=r"$C_{\mathrm{pre}}^{\mathrm{TD}}$",
            linewidth=lw_secondary,
            color="#d62728",
        )

        ax.plot(
            x,
            y_succ_mc,
            label=r"$C_{\mathrm{succ}}^{\mathrm{MC}}$",
            linewidth=lw_secondary,
            color="#9467bd",
        )

        ax.axhline(
            0.0,
            color="black",
            linestyle=":",
            linewidth=lw_reference,
            zorder=0,
        )

        ax.set_xlabel("Episode")
        ax.set_ylabel("Neighbor-shift coefficient")
        ax.set_xlim(0, xmax)
        ax.set_xticks(np.arange(0, xmax + 1, xtick_step))

        if is_cartpole(env_name):
            ax.set_ylim(-0.5, 0.5)
            ax.set_yticks([-0.5, -0.25, 0.0, 0.25, 0.5])
        else:
            ax.set_ylim(-1.0, 1.0)
            ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])

        clean_axis_6_1(ax)
        ax.legend(frameon=False, loc="upper right", handlelength=2.1)

        fig.tight_layout()

        safe_savefig_6_1(
            fig=fig,
            out_dir=out_dir,
            filename_stem=f"{env_prefix}_comparison",
            dpi=300,
        )

        plt.close(fig)


# ============================================================



def main():

    gamma = 0.99



    # experiments = [

    #     {

    #         "name": "MountainCar",

    #         "env_id": "MountainCar-v0",

    #         "policy_fn": mountain_car_velocity_policy,

    #         "init_state": np.array([-0.5, 0.0]),

    #         "max_steps": 500,

    #         "alpha": 0.01,

    #         "num_sweeps": 800,

    #         "num_tilings": 16,

    #         "tiles_per_dim": (8, 8),

    #         "normalize_features": False,

    #     },

    #     {

    #         "name": "Acrobot",

    #         "env_id": "Acrobot-v1",

    #         "policy_fn": acrobot_energy_policy,

    #         "init_state": np.array([0.1, 0.0, 0.0, 0.0]),

    #         "max_steps": 500,

    #         "alpha": 0.001,

    #         "num_sweeps": 900,

    #         "num_tilings": 8,

    #         "tiles_per_dim": (2, 2, 2, 2, 2, 2),

    #         "normalize_features": False,

    #     },

    # ]



    experiments = [



            # {

            #     "name": "Acrobot-AngleVel-4D-Tile-3x3",

            #     "env_id": "Acrobot-v1",

            #     "policy_fn": acrobot_energy_policy,

            #     "init_state": np.array([0.1, 0.0, 0.0, 0.0]),

            #     "max_steps": 500,

            #     "alpha": 0.001,

            #     "num_sweeps": 1000,

            #     "num_tilings": 2,

            #     "tiles_per_dim": (3, 3, 3, 3),

            #     "normalize_features": False,

            #     "feature_transform": "angle_velocity",

            # }

                    {

            "name": "MountainCar",

            "env_id": "MountainCar-v0",

            "policy_fn": mountain_car_velocity_policy,

            "init_state": np.array([-0.5, 0.0]), ## -0.5

            "max_steps": 500,

            "alpha": 0.01, ##0.01,

            "num_sweeps": 400, ### 800,

            "num_tilings": 16, ##  16

            "tiles_per_dim": (8, 8), ### (8,8)

            "normalize_features": False,

        }

    ]





    results = {}

    summaries = {}



    for cfg in experiments:

        print("\n" + "=" * 80)

        print("Running:", cfg["name"])

        print("=" * 80)



        traj = collect_fixed_trajectory(

            env_id=cfg["env_id"],

            policy_fn=cfg["policy_fn"],

            seed=0,

            init_state=cfg["init_state"],

            max_steps=cfg["max_steps"],

        )



        hist, summary = train_vanilla_td_and_measure(

            traj=traj,

            gamma=gamma,

            alpha=cfg["alpha"],

            num_sweeps=cfg["num_sweeps"],

            num_tilings=cfg["num_tilings"],

            tiles_per_dim=cfg["tiles_per_dim"],

            normalize_features=cfg["normalize_features"],

            num_checkpoints=100,

            feature_transform=cfg.get("feature_transform", "raw"),

        )



        results[cfg["name"]] = hist

        summaries[cfg["name"]] = summary



        print("Trajectory length:", summary["trajectory_length"])

        print("Feature dim:", summary["feature_dim"])

        print("Feature transform:", summary["feature_transform"])

        print("Tiles per dim:", summary["tiles_per_dim"])

        print("Num tilings:", summary["num_tilings"])

        print("Initial RMSE:", summary["initial_rmse"])

        print("Final RMSE:", summary["final_rmse"])

        print("Average feature cosine rho:", summary["mean_avg_rho"])

        print("Average raw overlap c_t:", summary["mean_avg_overlap"])

        print("Observed return from first state:", summary["total_observed_return"])







    for name, hist in results.items():

        valid = hist["normalized_rmse"] > 0.05

        episodes = hist["episode"][valid]

        c_succ = hist["C_succ_TD"][valid]



        pos = np.where(c_succ > 0)[0]



        print("\n", name)

        print("max raw C_rein:", np.nanmax(hist["C_rein"][valid]))

        print("max raw C_succ_TD:", np.nanmax(c_succ))

        print("first positive C_succ_TD episode:",

            episodes[pos[0]] if len(pos) > 0 else None)

        print("mean rho:", np.nanmean(hist["avg_rho"][valid]))

        plot_successor_error_results(
        results=results,
        out_dir='successor_error_reinforcement_plots',
        combined_filename_stem='mountaincar_section_6_1_triple',
        show_env_title=False,
    )



    # Save numeric summaries.

    os.makedirs("successor_error_reinforcement_plots", exist_ok=True)



    for env_name, hist in results.items():

        path = os.path.join(

            "successor_error_reinforcement_plots",

            env_name.lower() + "_history.csv",

        )



        # data = np.column_stack([

        #     hist["episode"],

        #     hist["C_rein"],

        #     hist["C_transfer"],

        #     hist["C_shift"],

        #     hist["D"],

        #     hist["rmse"],

        #     hist["normalized_rmse"],

        #     hist["avg_overlap"],

        #     hist["avg_rho"],

        # ])



        # header = (

        #     "episode,C_rein,C_transfer,C_shift,D,"

        #     "rmse,normalized_rmse,avg_overlap,avg_rho"

        # )

        data = np.column_stack([

            hist["episode"],



            hist["C_succ_TD"],

            hist["C_rein"],

            hist["C_transfer"],



            hist["C_pre_TD"],

            hist["C_succ_MC"],



            hist["D_succ_TD"],

            hist["D_pre_TD"],

            hist["D_succ_MC"],



            hist["rmse"],

            hist["normalized_rmse"],



            hist["avg_overlap"],

            hist["avg_rho"],

        ])



        header = (

            "episode,"

            "C_succ_TD,C_rein,C_transfer,"

            "C_pre_TD,C_succ_MC,"

            "D_succ_TD,D_pre_TD,D_succ_MC,"

            "rmse,normalized_rmse,"

            "avg_overlap,avg_rho"

        )

        np.savetxt(

            path,

            data,

            delimiter=",",

            header=header,

            comments="",

        )



        print("Saved CSV:", path)





if __name__ == "__main__":

    main()
