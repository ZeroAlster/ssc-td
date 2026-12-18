import numpy as np
import os
import matplotlib.pyplot as plt
from pathlib import Path





# Plot formatting
PAPER_STYLE = {
    "font_size": 15,
    "title_size": 17,
    "label_size": 16,
    "tick_size": 14,
    "legend_size": 13,
    "line_width": 3.0,
    "adaptive_line_width": 3.4,
}

ALGO_STYLES = {
    "vanilla": {
        "color": "#1f77b4",      # blue
        "linestyle": ":",        # dotted TD line
        "linewidth": 3.4,
        "marker": None,
        "markersize": 0,
         "zorder": 1,
        "label": "TD",
    },
    "ssc": {
        "color": "#ff7f0e",      # orange
        "linestyle": "-",
        "linewidth": PAPER_STYLE["line_width"],
        "marker": None,
        "markersize": 0,
         "zorder": 2,
        "label": "SSC-TD",
    },
    "adaptive_ssc": {
    "color": "#2ca02c",
    "linestyle": "-",
    "linewidth": PAPER_STYLE["adaptive_line_width"],
    "marker": "s",
    "markersize": 4,
    "markevery": 25,
     "zorder": 10,
    "label": "Adaptive SSC-TD",
},
}


def iter_results_in_plot_order(results):
    """
    Fixed plotting order:
        TD first,
        SSC-TD second,
        Adaptive SSC-TD last.

    This prevents TD at eta=0 from covering Adaptive SSC-TD at eta=0.
    """
    method_order = ["vanilla", "ssc", "adaptive_ssc"]

    for method in method_order:
        for key, hist in results.items():
            if hist["method"] == method:
                yield key, hist

def get_exact_history_series(hist, field, max_episode=None):
    """
    Minimal old-plot-compatible x-axis.

    No history['episode'] needed.
    Uses the same implicit axis as plt.plot(y):
        x = 0, 1, 2, ..., len(y)-1
    """

    import numpy as np

    y = np.asarray(hist[field], dtype=float)
    x = np.arange(len(y), dtype=int)

    if max_episode is not None:
        mask = x <= max_episode
        x = x[mask]
        y = y[mask]

    return x, y


# def make_plot_series(hist, field, initial_value=None, max_episode=None):
#     """
#     Builds a consistent episode axis.

#     If history already has an 'episode' field, use it.
#     Otherwise assume the stored values are post-episode values:
#         hist[field][0] = value after episode 1

#     Then optionally prepend the true initial value at episode 0.
#     """

#     import numpy as np

#     y = np.asarray(hist[field], dtype=float)

#     if "episode" in hist:
#         x = np.asarray(hist["episode"], dtype=int)
#     else:
#         # Stored values are after episodes 1, 2, ..., T
#         x = np.arange(1, len(y) + 1)

#     if initial_value is not None:
#         if len(x) == 0 or x[0] != 0:
#             x = np.concatenate([[0], x])
#             y = np.concatenate([[initial_value], y])

#     if max_episode is not None:
#         mask = x <= max_episode
#         x = x[mask]
#         y = y[mask]

#     return x, y

def save_section_6_2_individual_panels(
    results_by_pattern,
    out_dir="Section6_2_circular_results",
    max_episode=None,
    xtick_step=100,
    include_legend=True,
    show=False,
):
    """
    Saves each Section 6.2 subplot individually.

    For each pattern:
        1. normalized value error, log-y
        2. adaptive eta

    Saves both PNG and PDF.
    """

    import os
    import numpy as np
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)

    pattern_order = ["aligned", "alternating", "changing"]
    pattern_titles = {
        "aligned": "Aligned",
        "alternating": "Alternating",
        "changing": "Changing",
    }

    plt.rcParams.update({
        "font.size": PAPER_STYLE["font_size"],
        "axes.titlesize": PAPER_STYLE["title_size"],
        "axes.labelsize": PAPER_STYLE["label_size"],
        "xtick.labelsize": PAPER_STYLE["tick_size"],
        "ytick.labelsize": PAPER_STYLE["tick_size"],
        "legend.fontsize": PAPER_STYLE["legend_size"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    eps_plot = 1e-12

    for pattern in pattern_order:
        results = results_by_pattern[pattern]

        # ========================================================
        # 1. Individual normalized value error plot
        # ========================================================
        fig, ax = plt.subplots(figsize=(6.2, 4.6))

        for key, hist in results.items():
            method = hist["method"]

            if method not in ALGO_STYLES:
                continue

            style = ALGO_STYLES[method]

            # x, y = make_plot_series(
            #     hist,
            #     field="normalized_rmse",
            #     initial_value=1.0,
            #     max_episode=max_episode,
            # )
            
            # x, y = get_exact_history_series(
            #     hist,
            #     field="mean_eta",
            #     max_episode=max_episode,
            # )

            x, y = get_exact_history_series(
                hist,
                field="normalized_rmse",
                max_episode=max_episode,
            )

            y = np.maximum(y, eps_plot)

            ax.plot(
                x,
                y,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=style["linewidth"],
                marker=style.get("marker", None),
                markersize=style.get("markersize", 0),
                label=style["label"],
                markevery=style.get("markevery", None),
            )

        ax.set_yscale("log")
        ax.tick_params(axis="y", which="minor", labelleft=False)

        xmax = x[-1]
        ax.set_xticks(np.arange(0, xmax + 1, xtick_step))

        ax.set_title(pattern_titles[pattern])
        ax.set_xlabel("Episode")
        ax.set_ylabel("Normalized RMSE")

        clean_axis(ax, tick_fontsize=PAPER_STYLE["tick_size"])

        if include_legend:
            ax.legend(frameon=False, loc="best", handlelength=2.6)

        fig.tight_layout()

        png_path = os.path.join(out_dir, f"{pattern}_normalized_value_error_logy.png")
        pdf_path = os.path.join(out_dir, f"{pattern}_normalized_value_error_logy.pdf")

        fig.savefig(png_path, dpi=300, bbox_inches="tight")
        fig.savefig(pdf_path, bbox_inches="tight")

        if show:
            plt.show()

        plt.close(fig)

        print("Saved:", png_path)
        print("Saved:", pdf_path)

        # ========================================================
        # 2. Individual adaptive eta plot
        # ========================================================
        fig, ax = plt.subplots(figsize=(6.2, 4.6))

        for key, hist in results.items():
            method = hist["method"]

            if method not in ALGO_STYLES:
                continue

            style = ALGO_STYLES[method]

            # x, y = make_plot_series(
            #     hist,
            #     field="mean_eta",
            #     initial_value=0.0,
            #     max_episode=max_episode,
            # )
            eta_field = "episode_start_eta" if hist["method"] == "adaptive_ssc" else "mean_eta"

            x, y = get_exact_history_series(
                hist,
                field=eta_field,
                max_episode=max_episode,
            )
            ax.plot(
                x,
                y,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=style["linewidth"],
                marker=style.get("marker", None),
                markersize=style.get("markersize", 0),
                markevery=style.get("markevery", None),
                label=style["label"],
            )

        xmax = x[-1]
        ax.set_xticks(np.arange(0, xmax + 1, xtick_step))

        ax.set_ylim(-0.03, 0.95)

        ax.set_title(pattern_titles[pattern])
        ax.set_xlabel("Episode")
        ax.set_ylabel(r"Adaptive $\eta$")

        clean_axis(ax, tick_fontsize=PAPER_STYLE["tick_size"])

        if include_legend:
            ax.legend(frameon=False, loc="best", handlelength=2.6)

        fig.tight_layout()
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        #png_path = (out_dir / f"{filename}.png").resolve()
        #pdf_path = (out_dir / f"{filename}.pdf").resolve()

        fig.savefig(str(png_path), dpi=300, bbox_inches="tight")
        fig.savefig(str(pdf_path), bbox_inches="tight")

        print("Saved PNG:", png_path)
        print("Saved PDF:", pdf_path)

        if show:
            plt.show()

        plt.close(fig)

        # print("Saved:", png_path)
        # print("Saved:", pdf_path)

def clean_axis(ax, tick_fontsize=14):
    """
    Clean paper-style axis:
    - no grid
    - no top/right spines
    - larger readable tick labels
    """
    ax.grid(False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)

    ax.tick_params(axis="both", which="major", labelsize=tick_fontsize, width=1.2, length=5)
    ax.tick_params(axis="both", which="minor", width=1.0, length=3)






# Circular MDP experiment


def run_circular_mdp(
    num_states=20,
    num_episodes=500,
    alpha=0.01,
    gamma=0.99,
    eta_tdnots=0.5,
    init_mode="zero",
    init_scale=1.0,
    seed=0,
    window_width=4,
    normalize_features=False,
    reward_start=8,
    reward_width=4,
    reward_value=1.0,
    method_configs=None,
    init_pattern=None
):
    """
    Deterministic circular MDP policy-evaluation experiment.

    States:
        s0 -> s1 -> ... -> s_{N-1} -> s0

    Rewards:
        r(s) = reward_value for a contiguous reward segment
        r(s) = 0 elsewhere

    Methods:
        vanilla: ordinary linear TD
        gated: bounded eta TD-Gated
        tdnots: TDnots update
    """

    X = circular_tile_coding_features(
        num_states=num_states,
        window_width=window_width,
        normalize=normalize_features,
    )

    rewards = circular_reward_vector(
        num_states=num_states,
        reward_start=reward_start,
        reward_width=reward_width,
        reward_value=reward_value,
    )

    v_true = true_circular_values(
        num_states=num_states,
        gamma=gamma,
        rewards=rewards,
    )

    d = X.shape[1]

    if init_mode == "paper_pattern":
        if init_pattern is None:
            raise ValueError("init_pattern must be set when init_mode='paper_pattern'")

        v_manual = circular_initial_values(
            num_states=num_states,
            pattern=init_pattern,
        )

        w_init, v_init_desired, v_init_actual, init_fit_mse = initialize_weights_from_manual_values(
            X,
            v_manual,
        )


    elif init_mode == "zero":
        w_init = np.zeros(d)
        v_init_desired = X @ w_init
        v_init_actual = X @ w_init
        init_fit_mse = 0.0

    elif init_mode == "random_values":
        w_init, v_init_desired, v_init_actual, init_fit_mse = initialize_weights_from_random_values(
            X,
            init_scale=init_scale,
            seed=seed,
        )

    elif init_mode == "random_weights":
        rng = np.random.default_rng(seed)
        w_init = rng.normal(
            loc=0.0,
            scale=init_scale / np.sqrt(d),
            size=d,
        )
        v_init_desired = X @ w_init
        v_init_actual = X @ w_init
        init_fit_mse = 0.0

    elif init_mode == "manual_alternating":
        v_manual = np.zeros(num_states)

        v_manual[0] = 0.5

        for s in range(1, num_states):
            if s % 2 == 1:
                v_manual[s] = -1.0
            else:
                v_manual[s] = 1.0

        w_init, v_init_desired, v_init_actual, init_fit_mse = initialize_weights_from_manual_values(
            X,
            v_manual,
        )

    else:
        raise ValueError(f"Unknown init_mode: {init_mode}")

    print("Circular MDP")
    print("Initialization mode:", init_mode)
    print("Initial represented value mean:", np.mean(v_init_actual))
    print("Initial represented value std:", np.std(v_init_actual))
    print("Initial fit MSE:", init_fit_mse)
    print("Reward states:", np.where(rewards != 0.0)[0])

    if method_configs is None:
        method_configs = [
            {
                "key": "vanilla_default",
                "method": "vanilla",
                "label": rf"Vanilla $\alpha={alpha:g}$",
                "alpha": alpha,
                "lam": None,
                "eta": None,
                "eta_max": None,
            },
            {
                "key": "gated_default",
                "method": "gated",
                "label": rf"Gated $\alpha={alpha:g}, \eta_{{max}}=0.5$",
                "alpha": alpha,
                "lam": None,
                "eta": None,
                "eta_max": 0.5,
            },
            {
                "key": "tdnots_default",
                "method": "tdnots",
                "label": rf"TDnots $\alpha={alpha:g}, \eta={eta_tdnots:g}$",
                "alpha": alpha,
                "lam": None,
                "eta": eta_tdnots,
                "eta_max": None,
            },
        ]

    results = {}

    for cfg in method_configs:

        
        key = cfg["key"]
        method = cfg["method"]
        label = cfg["label"]
        alpha_cfg = cfg.get("alpha", alpha)
        eta_cfg = cfg.get("eta", 0.0)
        eta_max_cfg = cfg.get("eta_max", 0.0)
        p_cfg = cfg.get("p", 0.1)
        tau_cfg = cfg.get("tau", 0.01)

        if eta_cfg is None:
            eta_cfg = 0.0
        if eta_max_cfg is None:
            eta_max_cfg = 0.0
        if p_cfg is None:
            p_cfg = 0.1
        if tau_cfg is None:
            tau_cfg = 0.01

        w = w_init.copy()

        # Adaptive SSC state.
        eta_adapt = 0.0
        z_bar = 0.0
        u_bar = 0.0

        history = {
            "method": method,
            "label": label,
            "alpha": alpha_cfg,
            "eta": eta_cfg,
            "eta_max": eta_max_cfg,
            "p": p_cfg,
            "tau": tau_cfg,

            "mse": [],
            "rmse": [],
            "normalized_rmse": [],

            "mean_eta": [],
            "episode_start_eta": [],
            "z_bar": [],
            "u_bar": [],

            "mean_shift": [],
            "mean_abs_shift": [],

            "mean_delta": [],
            "mean_abs_delta": [],
            "rms_delta": [],
            "max_abs_delta": [],

            "value_start": [],
            "value_middle": [],
            "value_last": [],

            "final_values": None,
            "final_td_errors": None,
        }

        initial_v_hat = X @ w
        initial_mse = float(np.mean((initial_v_hat - v_true) ** 2))
        initial_rmse = float(np.sqrt(initial_mse))

        for ep in range(num_episodes):
            episode_start_eta = float(eta_adapt)
            episode_eta = []
            episode_shift = []
            episode_delta = []

            # These are used by Adaptive SSC-TD.
            prev_delta = None
            prev_c = None
            prev_w = None

            for s in range(num_states):
                next_s = (s + 1) % num_states

                x_t = X[s]
                x_next = X[next_s]

                # Current weights before the update.
                w_old = w.copy()

                delta_t = circular_td_error(
                    w=w_old,
                    X=X,
                    s=s,
                    gamma=gamma,
                    rewards=rewards,
                )

                c_t = float(np.dot(x_t, x_next))

                episode_delta.append(delta_t)

                if method == "vanilla":
                    eta_used = 0.0
                    delta_w = vanilla_td_update(
                        delta_t=delta_t,
                        x_t=x_t,
                        alpha=alpha_cfg,
                    )

                elif method == "ssc":
                    eta_used = eta_cfg
                    delta_w, rho_t, denom_t = ssc_td_update(
                        delta_t=delta_t,
                        x_t=x_t,
                        x_next=x_next,
                        alpha=alpha_cfg,
                        eta=eta_used,
                    )

                elif method == "adaptive_ssc":
                    eta_used = eta_adapt

                    delta_w, rho_t, denom_t = ssc_td_update(
                        delta_t=delta_t,
                        x_t=x_t,
                        x_next=x_next,
                        alpha=alpha_cfg,
                        eta=eta_used,
                    )

                    # We update eta using the previous transition's shift effect.
                    # For s=0 we skip because there is no previous transition
                    # inside this sweep.
                    if prev_delta is not None:
                        # Current TD error evaluated at previous weights,
                        # matching the paper's frozen-weight sign test.
                        delta_current_at_prev_w = circular_td_error(
                            w=prev_w,
                            X=X,
                            s=s,
                            gamma=gamma,
                            rewards=rewards,
                        )

                        z_t = prev_delta * delta_current_at_prev_w * prev_c

                        eta_adapt, z_bar, u_bar = adaptive_ssc_eta_update(
                            z_bar=z_bar,
                            u_bar=u_bar,
                            z_t=z_t,
                            eta_max=eta_max_cfg,
                            tau=tau_cfg,
                            p=p_cfg,
                        )

                else:
                    raise ValueError(f"Unknown method: {method}")

                shift = float(np.dot(x_next, delta_w))

                w = w_old + delta_w

                episode_eta.append(float(eta_used))
                episode_shift.append(shift)

                # Cache this transition for the next-step adaptive sign test.
                prev_delta = float(delta_t)
                prev_c = float(c_t)
                prev_w = w_old.copy()

            v_hat = X @ w
            mse = float(np.mean((v_hat - v_true) ** 2))
            rmse = float(np.sqrt(mse))
            normalized_rmse = rmse / (initial_rmse + 1e-12)

            episode_delta = np.asarray(episode_delta, dtype=float)

            history["mse"].append(mse)
            history["rmse"].append(rmse)
            history["normalized_rmse"].append(normalized_rmse)

            history["mean_eta"].append(float(np.mean(episode_eta)))
            history["episode_start_eta"].append(episode_start_eta)
            history["z_bar"].append(float(z_bar))
            history["u_bar"].append(float(u_bar))

            history["mean_shift"].append(float(np.mean(episode_shift)))
            history["mean_abs_shift"].append(float(np.mean(np.abs(episode_shift))))

            history["mean_delta"].append(float(np.mean(episode_delta)))
            history["mean_abs_delta"].append(float(np.mean(np.abs(episode_delta))))
            history["rms_delta"].append(float(np.sqrt(np.mean(episode_delta ** 2))))
            history["max_abs_delta"].append(float(np.max(np.abs(episode_delta))))

            history["value_start"].append(float(v_hat[0]))
            history["value_middle"].append(float(v_hat[num_states // 2]))
            history["value_last"].append(float(v_hat[-1]))

        history["final_values"] = X @ w
        history["final_td_errors"] = compute_all_circular_td_errors(
            w=w,
            X=X,
            gamma=gamma,
            rewards=rewards,
        )

        results[key] = history

    init_info = {
        "env_type": "circular",
        "init_mode": init_mode,
        "init_scale": init_scale,
        "seed": seed,
        "window_width": window_width,
        "normalize_features": normalize_features,
        "reward_start": reward_start,
        "reward_width": reward_width,
        "reward_value": reward_value,
        "rewards": rewards,
        "v_init_desired": v_init_desired,
        "v_init_actual": v_init_actual,
        "init_fit_mse": init_fit_mse,
    }

    return results, v_true, X, init_info


def circular_tile_coding_features(num_states, window_width=4, normalize=False):
    """
    Circular sliding-window overlapping binary features.

    Example with num_states=8, window_width=4:

        s0 -> active {0, 1, 2, 3}
        s1 -> active {1, 2, 3, 4}
        s2 -> active {2, 3, 4, 5}
        ...
        s7 -> active {7, 0, 1, 2}

    So s_{N-1} and s_0 are also close.
    """

    if window_width > num_states:
        raise ValueError("window_width must be <= num_states for circular features")

    X = np.zeros((num_states, num_states))

    for s in range(num_states):
        for j in range(window_width):
            idx = (s + j) % num_states
            X[s, idx] = 1.0

    if normalize:
        X = X / np.sqrt(window_width)

    return X

def true_circular_values(num_states, gamma, rewards):
    """
    Exact discounted values for deterministic circular MDP.

    Dynamics:
        s -> (s + 1) mod N

    Bellman equation:
        V(s) = r(s) + gamma V((s + 1) mod N)

    Closed form:
        V(s) = sum_{k=0}^{N-1} gamma^k r(s+k mod N) / (1 - gamma^N)
    """

    v_true = np.zeros(num_states)

    discount_cycle = 1.0 - gamma ** num_states

    for s in range(num_states):
        total = 0.0

        for k in range(num_states):
            s_k = (s + k) % num_states
            total += (gamma ** k) * rewards[s_k]

        v_true[s] = total / discount_cycle

    return v_true

def circular_td_error(w, X, s, gamma, rewards):
    """
    TD error for deterministic circular MDP.

    Dynamics:
        s -> (s + 1) mod N

    TD error:
        delta(s) = r(s) + gamma V(next_s) - V(s)
    """

    num_states = X.shape[0]

    next_s = (s + 1) % num_states

    v_s = np.dot(w, X[s])
    v_next = np.dot(w, X[next_s])

    delta = rewards[s] + gamma * v_next - v_s

    return delta


def compute_episode_aggregate_eta_gate_circular(w, X, gamma, rewards, eta_max, eps=1e-8):
    """
    Aggregate alignment for circular MDP.

    We use all transitions:
        s -> (s + 1) mod N

    A_agg = sum_s delta(s) delta(next_s) <x_s, x_next>
            /
            sum_s |delta(s)| |delta(next_s)| ||x_s|| ||x_next||

    eta_agg = eta_max * clip(-A_agg, 0, 1)
    """

    if eta_max is None:
        eta_max = 0.0

    num_states = X.shape[0]

    total_num = 0.0
    total_den = 0.0

    for s in range(num_states):
        next_s = (s + 1) % num_states

        x_t = X[s]
        x_next = X[next_s]

        delta_t = circular_td_error(w, X, s, gamma, rewards)
        delta_next = circular_td_error(w, X, next_s, gamma, rewards)

        A_num, A_den = alignment_num_den(
            delta_t,
            delta_next,
            x_t,
            x_next,
            eps=eps,
        )

        total_num += A_num
        total_den += A_den

    A_agg = total_num / (total_den + eps)

    harmfulness = np.clip(-A_agg, 0.0, 1.0)
    eta_agg = eta_max * harmfulness

    return A_agg, eta_agg


def compute_all_circular_td_errors(w, X, gamma, rewards):
    """
    Computes TD errors for all states in circular MDP.
    """

    num_states = X.shape[0]
    deltas = np.zeros(num_states)

    for s in range(num_states):
        deltas[s] = circular_td_error(w, X, s, gamma, rewards)

    return deltas

def circular_reward_vector(num_states, reward_start=19, reward_width=1, reward_value=1.0):
    """
    Reward attached to current state s.

    Transition:
        s -> (s + 1) mod num_states

    Reward:
        r(s) = reward_value if s is inside reward segment
        r(s) = 0 otherwise

    Example:
        reward_start=8, reward_width=4
        gives reward at states 8, 9, 10, 11.
    """

    rewards = np.zeros(num_states)

    for j in range(reward_width):
        s = (reward_start + j) % num_states
        rewards[s] = reward_value

    return rewards












# One-hot state features with a shared global feature.
def one_hot_plus_global_features(num_states, global_value=2.0, normalize=False):
    """
    Feature vector:
        x_s = [global_value, one_hot(s)]

    Dimension:
        d = num_states + 1

    Example for num_states=5 and global_value=5:
        s0 -> [5, 1, 0, 0, 0, 0]
        s1 -> [5, 0, 1, 0, 0, 0]
        s2 -> [5, 0, 0, 1, 0, 0]
    """

    X = np.zeros((num_states, num_states + 1))

    # Shared global feature
    X[:, 0] = global_value

    # One-hot state identity features
    for s in range(num_states):
        X[s, s + 1] = 1.0

    if normalize:
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        X = X / (norms + 1e-8)

    return X

# def tile_coding_features(num_states, num_tilings=8, tiles_per_tiling=8):

#     d = num_tilings * tiles_per_tiling
#     X = np.zeros((num_states, d))

#     for s in range(num_states):
#         z = s / (num_states - 1)

#         for tiling in range(num_tilings):
#             # Small offset per tiling
#             offset = (tiling / num_tilings) / tiles_per_tiling
#             shifted_z = z + offset

#             tile = int(np.floor(shifted_z * tiles_per_tiling))
#             tile = min(max(tile, 0), tiles_per_tiling - 1)

#             idx = tiling * tiles_per_tiling + tile
#             X[s, idx] = 1.0

#     # Normalize active features
#     X = X / np.sqrt(num_tilings)
#     return X

def tile_coding_features(num_states, window_width=4, normalize=True):
    """
    Sliding-window overlapping binary features.

    Example with window_width=4:

        s0 -> [1, 1, 1, 1, 0, 0, 0, ...]
        s1 -> [0, 1, 1, 1, 1, 0, 0, ...]
        s2 -> [0, 0, 1, 1, 1, 1, 0, ...]

    Adjacent states share window_width - 1 active features.

    Feature dimension:
        d = num_states + window_width - 1

    If normalize=True, each feature vector has norm 1.
    """

    d = num_states + window_width - 1
    X = np.zeros((num_states, d))

    for s in range(num_states):
        X[s, s:s + window_width] = 1.0

    if normalize:
        X = X / np.sqrt(window_width)

    return X
# Compute the true values for all states.
###
def true_chain_values(num_states, gamma):
    """
    Chain:
        s0 -> s1 -> ... -> s_{N-1} -> terminal

    Reward is 0 everywhere except transition s_{N-1} -> terminal,
    where reward is +1.

    Therefore:
        V(s_{N-1}) = 1
        V(s_{N-2}) = gamma
        ...
        V(s_i) = gamma^{N-1-i}
    """
    return np.array([gamma ** (num_states - 1 - s) for s in range(num_states)]) # Unit reward on the terminal transition.
    """
    All rewards are zero, so true value is zero everywhere.
    """
    #return np.zeros(num_states)


# One-step TD error for the chain.

def chain_td_error(w, X, s, gamma):
    """
    TD error for deterministic chain.

    Reward:
        r=1 only on transition from last state to terminal.
        r=0 otherwise.
    """
    num_states = X.shape[0]

    v_s = np.dot(w, X[s])

    if s == num_states - 1:
        # Last transition: s_{N-1} -> terminal, reward +1
        return 1.0 - v_s
        #return 0.0 -v_s 
        #return 0
    else:
        v_next = np.dot(w, X[s + 1])
        return 0.0 + gamma * v_next - v_s


def compute_all_chain_td_errors(w, X, gamma):
    """
    Computes TD errors for all states in the chain using current weights.
    """
    num_states = X.shape[0]
    deltas = np.zeros(num_states)

    for s in range(num_states):
        deltas[s] = chain_td_error(w, X, s, gamma)

    return deltas


def normalized_alignment(delta_t, delta_next, x_t, x_next, eps_delta=1e-8, eps_x=1e-8):
    numerator = delta_t * delta_next * np.dot(x_t, x_next)
    denominator = (
        (abs(delta_t) + eps_delta)
        * (abs(delta_next) + eps_delta)
        * (np.linalg.norm(x_t) + eps_x)
        * (np.linalg.norm(x_next) + eps_x)
    )
    return numerator / denominator


def vanilla_td_update(delta_t, x_t, alpha):
    return alpha * delta_t * x_t


# Average the per-transition ratios E[x/y] with equal weights.

# def gated_target_shift_update(delta_t, delta_next, x_t, x_next, alpha, lam):
#     """
#     K=1 limits target-shift control to the immediate successor.

#     Objective:
#         min_Delta -delta_t x_t^T Delta
#                   + (1/(2 alpha)) ||Delta||^2
#                   + (c_t/2) (x_next^T Delta)^2

#     where:
#         c_t = lam * [-Abar_t]_+
#     """
#     Abar = normalized_alignment(delta_t, delta_next, x_t, x_next)
#     c_t = lam * max(0.0, -Abar)

#     numerator = alpha * c_t * np.dot(x_next, x_t)
#     denominator = 1.0 + alpha * c_t * np.dot(x_next, x_next)

#     correction = (numerator / denominator) * x_next

#     delta_w = alpha * delta_t * (x_t - correction)

#     return delta_w, Abar, c_t


# Take the ratio of the averages E[x]/E[y].

# C parameterization

# def gated_target_shift_update_with_c(delta_t, x_t, x_next, alpha, c_t, eps=1e-8):
#     """
#     Gated target-shift TD update using externally computed c_t.

#     Here c_t can come from aggregate alignment:
#         c_t = lambda * max(0, -A_aggregate)
#     """

#     dot = np.dot(x_next, x_t)
#     norm_next_sq = np.dot(x_next, x_next)

#     correction_coeff = (alpha * c_t * dot) / (1.0 + alpha * c_t * norm_next_sq + eps)

#     delta_w = alpha * delta_t * (x_t - correction_coeff * x_next)

#     return delta_w


# TD-Gated with the eta parameterization

def gated_target_shift_update_eta(delta_t, x_t, x_next, alpha, eta, eps=1e-8):
    """
    Eta-parameterized TD-Gated update.

    eta = fraction of next-state target shift removed.
    eta=0 gives vanilla TD.
    eta close to 1 strongly suppresses target shift.
    """

    dot = np.dot(x_t, x_next)
    norm_next_sq = np.dot(x_next, x_next)

    correction_coeff = eta * dot / (norm_next_sq + eps)

    delta_w = alpha * delta_t * (x_t - correction_coeff * x_next)

    return delta_w


# C parameterization

# def compute_episode_aggregate_gate(w, X, gamma, lam, eps=1e-8):
#     """
#     Computes Arsalan-style aggregate alignment over one chain episode:

#         A_agg = sum_i X_i / sum_i Y_i

#     Then:
#         c_agg = lambda * max(0, -A_agg)
#     """

#     num_states = X.shape[0]

#     total_num = 0.0
#     total_den = 0.0

#     for s in range(num_states - 1):
#         x_t = X[s]
#         x_next = X[s + 1]

#         delta_t = chain_td_error(w, X, s, gamma)
#         delta_next = chain_td_error(w, X, s + 1, gamma)

#         A_num, A_den = alignment_num_den(delta_t, delta_next, x_t, x_next, eps=eps)

#         total_num += A_num
#         total_den += A_den

#     A_agg = total_num / (total_den + eps)

#     c_agg = lam * max(0.0, -A_agg)

#     return A_agg, c_agg


# Eta parameterization
def compute_episode_aggregate_eta_gate(w, X, gamma, eta_max, eps=1e-8):
    """
    Computes aggregate alignment and converts it to a bounded eta gate.

    eta_agg = eta_max * clip(-A_agg, 0, 1)
    """

    num_states = X.shape[0]

    total_num = 0.0
    total_den = 0.0

    for s in range(num_states - 1):
        x_t = X[s]
        x_next = X[s + 1]

        delta_t = chain_td_error(w, X, s, gamma)
        delta_next = chain_td_error(w, X, s + 1, gamma)

        A_num, A_den = alignment_num_den(
            delta_t,
            delta_next,
            x_t,
            x_next,
            eps=eps,
        )

        total_num += A_num
        total_den += A_den

    A_agg = total_num / (total_den + eps)

    harmfulness = np.clip(-A_agg, 0.0, 1.0)

    eta_agg = eta_max * harmfulness

    return A_agg, eta_agg

def tdnots_update(delta_t, x_t, x_next, alpha, eta, eps=1e-8):
    """
    TDnots update:

        Delta w =
            alpha * delta_t / (1 - eta * rho^2)
            * (x_t - eta * (x_t^T x_next / ||x_next||^2) x_next)

    eta in [0, 1). Use eta < 1 when x_t and x_next are nearly parallel.
    """

    dot = np.dot(x_t, x_next)
    norm_t = np.linalg.norm(x_t)
    norm_next_sq = np.dot(x_next, x_next)
    norm_next = np.sqrt(norm_next_sq)

    rho = dot / ((norm_t * norm_next) + eps)

    denom = 1.0 - eta * (rho ** 2)

    # Safety guard: if eta is too close to 1 and rho^2 is close to 1,
    # denominator can become tiny.
    if abs(denom) < eps:
        denom = np.sign(denom) * eps if denom != 0 else eps

    projected_direction = x_t - eta * (dot / (norm_next_sq + eps)) * x_next

    delta_w = (alpha * delta_t / denom) * projected_direction

    return delta_w, rho, denom



# Two-state example. This variant still requires adaptation.

# The two-state update is pending.

def run_toy(
    num_episodes=1000,
    alpha=0.05,
    gamma=0.9,
    eps_feature=0.05,
    lam=20.0,
    eta_tdnots=0.5,
    r0=1.0,
    r1=-1.0,
):
    """
    Deterministic toy chain:

        s0 --r0--> s1 --r1--> terminal

    Features:
        x0 = [1, 0]
        x1 = [1, eps_feature]

    True values:
        V(s1) = r1  
        V(s0) = r0 + gamma * r1 
    """

    x0 = np.array([1.0, 0.0])
    x1 = np.array([1.0, eps_feature])

    true_v0 = r0 + gamma * r1
    true_v1 = r1

    results = {}

    for method in ["vanilla", "gated", "tdnots"]:
        w = np.zeros(2)

        history = {
            "v0": [],
            "v1": [],
            "mse": [],
            "Abar": [],
            "c": [],
            "shift_on_s1": [],
                "delta0": [],
                "delta1": [],
                "delta0_delta1": [],
                "abs_delta0": [],
                "abs_delta1": [],
                "signed_alignment_raw": [],
                "cos_sim": [],
                "rho": [],
        "tdnots_denom": [],
        }

        for ep in range(num_episodes):
            # Compute TD errors using current weights.
            # This is a one-step delayed-style update because the update for s0 uses delta1.
            v0 = np.dot(w, x0)
            v1 = np.dot(w, x1)

            delta0 = r0 + gamma * v1 - v0
            delta1 = r1 - v1  # terminal after s1

            cos_sim = np.dot(x0, x1) / (np.linalg.norm(x0) * np.linalg.norm(x1) + 1e-8)

            history["delta0"].append(delta0)
            history["delta1"].append(delta1)
            history["delta0_delta1"].append(delta0 * delta1)
            history["abs_delta0"].append(abs(delta0))
            history["abs_delta1"].append(abs(delta1))
            history["cos_sim"].append(cos_sim)

            # Raw magnitude-aware target-shift alignment:
            # positive = helpful, negative = harmful
            signed_alignment_raw = delta0 * delta1 * cos_sim
            history["signed_alignment_raw"].append(signed_alignment_raw)


            Abar = normalized_alignment(delta0, delta1, x0, x1)
            c_t = 0.0
            rho_t = np.nan
            tdnots_denom = np.nan

            if method == "vanilla":
                delta_w0 = vanilla_td_update(delta0, x0, alpha)

            elif method == "gated":
                delta_w0, Abar, c_t = gated_target_shift_update(
                    delta0, delta1, x0, x1, alpha, lam
                )

            elif method == "tdnots":
                delta_w0, rho_t, tdnots_denom = tdnots_update(
                    delta0, x0, x1, alpha, eta_tdnots
                )

            else:
                raise ValueError(f"Unknown method: {method}")

            # Change in V(s1) caused by the update at s0.
            shift_on_s1 = np.dot(x1, delta_w0)

            # apply update at s0.
            w = w + delta_w0

            # Then do ordinary TD update at s1.
            v1_after = np.dot(w, x1)
            delta1_after = r1 - v1_after
            w = w + alpha * delta1_after * x1

            v0_new = np.dot(w, x0)
            v1_new = np.dot(w, x1)

            mse = 0.5 * ((v0_new - true_v0) ** 2 + (v1_new - true_v1) ** 2)

            history["v0"].append(v0_new)
            history["v1"].append(v1_new)
            history["mse"].append(mse)
            history["Abar"].append(Abar)
            history["c"].append(c_t)
            history["shift_on_s1"].append(shift_on_s1)

            history["rho"].append(rho_t)
            history["tdnots_denom"].append(tdnots_denom)
        
        results[method] = history

    return results, (true_v0, true_v1)



# Hyperparameter tuning
def make_method_configs(
    vanilla_alphas=(0.057,),
    ssc_alphas=(0.057,),
    ssc_etas=(0.9,),
    adaptive_ssc_alphas=(0.057,),
    adaptive_eta_maxs=(0.9,),
    adaptive_ps=(0.1,),
    adaptive_taus=(0.01,),
):
    """
    Creates method configurations.

    Methods:
        vanilla       : ordinary TD
        ssc           : fixed-eta SSC-TD
        adaptive_ssc  : Adaptive SSC-TD
    """

    configs = []

    for a in vanilla_alphas:
        configs.append({
            "key": f"vanilla_a{a:g}",
            "method": "vanilla",
            "label": rf"TD $\alpha={a:g}$",
            "alpha": a,
            "eta": 0.0,
            "eta_max": 0.0,
            "p": None,
            "tau": None,
        })

    for a in ssc_alphas:
        for eta in ssc_etas:
            configs.append({
                "key": f"ssc_a{a:g}_eta{eta:g}",
                "method": "ssc",
                "label": rf"SSC-TD $\alpha={a:g}, \eta={eta:g}$",
                "alpha": a,
                "eta": eta,
                "eta_max": 0.0,
                "p": None,
                "tau": None,
            })

    for a in adaptive_ssc_alphas:
        for eta_max in adaptive_eta_maxs:
            for p in adaptive_ps:
                for tau in adaptive_taus:
                    configs.append({
                        "key": f"adaptive_ssc_a{a:g}_etamax{eta_max:g}_p{p:g}_tau{tau:g}",
                        "method": "adaptive_ssc",
                        "label": rf"Adaptive SSC-TD $\alpha={a:g}, \eta_{{max}}={eta_max:g}, p={p:g}$",
                        "alpha": a,
                        "eta": 0.0,
                        "eta_max": eta_max,
                        "p": p,
                        "tau": tau,
                    })

    return configs

###############################

def run_chain_mdp(
    num_states=20,
    num_episodes=500,
    alpha=0.05,
    gamma=0.99,
    num_tilings=8,
    tiles_per_tiling=8,
    lam=20.0,
    eta_tdnots=0.5,
    init_mode="zero",
    init_scale=1.0,
    seed=0,
    feature_type="tile",
    global_value=5.0,
    normalize_features=False,
    method_configs=None,
    window_width=4,
):
    """
    20-state deterministic chain policy-evaluation experiment.

    States:
        s0 -> s1 -> ... -> s_{N-1} -> terminal

    Rewards:
        r=0 everywhere except s_{N-1} -> terminal, where r=+1.

    Methods:
        vanilla: ordinary linear TD
        gated: target-shift-gated TD
        tdnots: TDnots update
    """
    if feature_type == "tile":
        # X = tile_coding_features(
        #     num_states=num_states,
        #     window_width=4,
        #     normalize=False,
        # )
        X = tile_coding_features(
    num_states=num_states,
    window_width=window_width,
    normalize=False,
        )

    elif feature_type == "onehot_global":
        X = one_hot_plus_global_features(
            num_states=num_states,
            global_value=global_value,
            normalize=normalize_features,
        )

    else:
        raise ValueError(f"Unknown feature_type: {feature_type}")
    
    d = X.shape[1]
    v_true = true_chain_values(num_states, gamma)



    if init_mode == "zero":
        w_init = np.zeros(d)
        v_init_desired = X @ w_init
        v_init_actual = X @ w_init
        init_fit_mse = 0.0

    elif init_mode == "random_values":
        w_init, v_init_desired, v_init_actual, init_fit_mse = initialize_weights_from_random_values(
            X,
            init_scale=init_scale,
            seed=seed,
        )

    elif init_mode == "random_weights":
        rng = np.random.default_rng(seed)
        w_init = rng.normal(loc=0.0, scale=init_scale / np.sqrt(d), size=d)
        v_init_desired = X @ w_init
        v_init_actual = X @ w_init
        init_fit_mse = 0.0
    
    elif init_mode == "manual_alternating":
        v_manual = np.zeros(num_states)

        # First state initialized to 1/2
        v_manual[0] = 0.5

        # Then alternate: -1, +1, -1, +1, ...
        for s in range(1, num_states):
            if s % 2 == 1:
                v_manual[s] = -1.0
            else:
                v_manual[s] = 1.0

        w_init, v_init_desired, v_init_actual, init_fit_mse = initialize_weights_from_manual_values(
            X,
            v_manual,
        )

    else:
        raise ValueError(f"Unknown init_mode: {init_mode}")

    print("Initialization mode:", init_mode)
    print("Initial represented value mean:", np.mean(v_init_actual))
    print("Initial represented value std:", np.std(v_init_actual))
    print("Initial fit MSE:", init_fit_mse)



    results = {}



    if method_configs is None:

        method_configs = [
            {
                "key": "vanilla_default",
                "method": "vanilla",
                "label": rf"Vanilla $\alpha={alpha:g}$",
                "alpha": alpha,
                "lam": None,
                "eta": None,
            },

            {
                "key": "gated_default",
                "method": "gated",
                "label": rf"Gated $\alpha={alpha:g}, \eta_{{max}}=0.5$",
                "alpha": alpha,
                "lam": None,
                "eta": None,
                "eta_max": 0.5,
            },

            {
                "key": "tdnots_default",
                "method": "tdnots",
                "label": rf"TDnots $\alpha={alpha:g}, \eta={eta_tdnots:g}$",
                "alpha": alpha,
                "lam": None,
                "eta": eta_tdnots,
            },
        ]

    
    # for method in ["vanilla", "gated", "tdnots"]:
    #     #w = np.zeros(d)
    #     w = w_init.copy()
    for cfg in method_configs:
        key = cfg["key"]
        method = cfg["method"]
        label = cfg["label"]

        alpha_cfg = cfg.get("alpha", alpha)
        lam_cfg = cfg.get("lam", lam)
        eta_cfg = cfg.get("eta", eta_tdnots)
        # Upper bound on eta for TD-Gated.

        eta_max_cfg = cfg.get("eta_max", 0.5)

        eta_max_cfg = cfg.get("eta_max", 0.5)

        # For Vanilla and TDnots, eta_max is irrelevant.
        # Set it to 0.0 to avoid None * float errors.
        if eta_max_cfg is None:
            eta_max_cfg = 0.0

        if lam_cfg is None:
            lam_cfg = lam

        if eta_cfg is None:
            eta_cfg = eta_tdnots
            
        # if lam_cfg is None:
        #     lam_cfg = lam

        # if eta_cfg is None:
        #     eta_cfg = eta_tdnots

        w = w_init.copy()

        history = {
                "method": method,
                "label": label,
                "alpha": alpha_cfg,
                "lam": lam_cfg,
                "eta": eta_cfg,
            "aggregate_Abar": [],
            "mean_eta": [],
            "mse": [],
            #"mean_Abar": [],
            #"frac_positive_Abar": [],
            "mean_eta": [],
            "mean_shift": [],
            "mean_abs_shift": [],
            "value_start": [],
            "value_middle": [],
            "value_last": [],
            "final_values": None,
            "eta_max": eta_max_cfg,
            "mean_delta": [],
            "mean_abs_delta": [], # TD errors
            "rms_delta": [],
            "max_abs_delta": [],
            "terminal_delta": [],
            "final_td_errors": None
        }

        # for ep in range(num_episodes):
        #     episode_Abar = []
        #     episode_c = []
        #     episode_shift = []

        for ep in range(num_episodes):
            episode_c = []
            episode_shift = []
            episode_delta = []

            # Compute Arsalan-style aggregate gate once per episode
            # A_agg, c_agg = compute_episode_aggregate_gate(
            #     w=w,
            #     X=X,
            #     gamma=gamma,
            #     lam=lam,
            # )
            # A_agg, c_agg = compute_episode_aggregate_gate(
            # w=w,
            # X=X,
            # gamma=gamma,
            # lam=lam_cfg,
            A_agg, eta_agg = compute_episode_aggregate_eta_gate(
            w=w,
            X=X,
            gamma=gamma,
            eta_max=eta_max_cfg,)
        

            # Traverse fixed chain once.
            for s in range(num_states):
                x_t = X[s]
                delta_t = chain_td_error(w, X, s, gamma)

                # Track TD error used by the update
                episode_delta.append(delta_t)

                # Terminal transition has no next nonterminal target-shift state.
                if s == num_states - 1:
                    #delta_w = vanilla_td_update(delta_t, x_t, alpha)
                    delta_w = vanilla_td_update(delta_t, x_t, alpha_cfg)

                    Abar = 0.0
                    c_t = 0.0
                    shift = 0.0

                else:
                    x_next = X[s + 1]

                    # One-step lookahead TD error.
                    # In strict online code, this is available after observing the next transition.
                    delta_next = chain_td_error(w, X, s + 1, gamma)

                    Abar = normalized_alignment(delta_t, delta_next, x_t, x_next)

                    # if method == "vanilla":
                    #     delta_w = vanilla_td_update(delta_t, x_t, alpha)
                    #     c_t = 0.0

                    # elif method == "gated":
                    #     delta_w, Abar, c_t = gated_target_shift_update(
                    #         delta_t, delta_next, x_t, x_next, alpha, lam
                    #     )

                    # elif method == "tdnots":
                    #     delta_w, rho_t, denom_t = tdnots_update(
                    #         delta_t, x_t, x_next, alpha, eta_tdnots
                    #     )
                    #     c_t = 0.0

                    # else:
                    #     raise ValueError(f"Unknown method: {method}")

                    if method == "vanilla":
                        delta_w = vanilla_td_update(
                            delta_t,
                            x_t,
                            alpha_cfg,
                        )
                        c_t = 0.0

                    elif method == "gated":
                        delta_w = gated_target_shift_update_eta(
                            delta_t=delta_t,
                            x_t=x_t,
                            x_next=x_next,
                            alpha=alpha_cfg,
                            eta=eta_agg,
                        )
                        eta_t = eta_agg

                    elif method == "tdnots":
                        delta_w, rho_t, denom_t = tdnots_update(
                            delta_t,
                            x_t,
                            x_next,
                            alpha_cfg,
                            eta_cfg,
                        )
                        c_t = 0.0

                    else:
                        raise ValueError(f"Unknown method: {method}")

                    shift = np.dot(x_next, delta_w)

                w = w + delta_w

                if s < num_states - 1:
                    episode_c.append(c_t)
                    episode_shift.append(shift)
            # ----------------------------------------------------
            # End-of-episode diagnostics
            # ----------------------------------------------------
            v_hat = X @ w
            mse = np.mean((v_hat - v_true) ** 2)

            history["mse"].append(mse)
            history["aggregate_Abar"].append(A_agg)

            if len(episode_c) > 0:
                history["mean_eta"].append(np.mean(episode_c))
                history["mean_shift"].append(np.mean(episode_shift))
                history["mean_abs_shift"].append(np.mean(np.abs(episode_shift)))
            else:
                history["mean_eta"].append(0.0)
                history["mean_shift"].append(0.0)
                history["mean_abs_shift"].append(0.0)

            history["value_start"].append(v_hat[0])
            history["value_middle"].append(v_hat[num_states // 2])
            history["value_last"].append(v_hat[-1])

            # TD-error diagnostics
            episode_delta = np.asarray(episode_delta, dtype=float)

            history["mean_delta"].append(float(np.mean(episode_delta)))
            history["mean_abs_delta"].append(float(np.mean(np.abs(episode_delta))))
            history["rms_delta"].append(float(np.sqrt(np.mean(episode_delta ** 2))))
            history["max_abs_delta"].append(float(np.max(np.abs(episode_delta))))
            history["terminal_delta"].append(float(episode_delta[-1]))



        history["final_values"] = X @ w
        history["final_td_errors"] = compute_all_chain_td_errors(w, X, gamma)
        #results[method] = history
        results[key] = history

    init_info = {
        "init_mode": init_mode,
        "init_scale": init_scale,
        "seed": seed,
        "feature_type": feature_type,
        "global_value": global_value,
        "normalize_features": normalize_features,
        "v_init_desired": v_init_desired,
        "v_init_actual": v_init_actual,
        "init_fit_mse": init_fit_mse,
    }

    return results, v_true, X, init_info

    #         v_hat = X @ w
    #         mse = np.mean((v_hat - v_true) ** 2)

    #         history["mse"].append(mse)

    #         if len(episode_Abar) > 0:
    #             history["mean_Abar"].append(np.mean(episode_Abar))
    #             history["frac_positive_Abar"].append(np.mean(np.array(episode_Abar) > 0))
    #             history["mean_eta"].append(np.mean(episode_c))
    #             history["mean_shift"].append(np.mean(episode_shift))
    #             history["mean_abs_shift"].append(np.mean(np.abs(episode_shift)))
    #         else:
    #             history["mean_Abar"].append(0.0)
    #             history["frac_positive_Abar"].append(0.0)
    #             history["mean_eta"].append(0.0)
    #             history["mean_shift"].append(0.0)
    #             history["mean_abs_shift"].append(0.0)

    #         history["value_start"].append(v_hat[0])
    #         history["value_middle"].append(v_hat[num_states // 2])
    #         history["value_last"].append(v_hat[-1])

    #     history["final_values"] = X @ w
    #     results[method] = history

    # init_info = {
    # "init_mode": init_mode,
    # "init_scale": init_scale,
    # "seed": seed,
    # "v_init_desired": v_init_desired,
    # "v_init_actual": v_init_actual,
    # "init_fit_mse": init_fit_mse,
    # }
    # return results, v_true, X ,init_info

def plot_curve(y, label, idx=0, method=None):
    n = len(y)
    markevery = max(1, n // 25)

    linestyles = ["-", "--", "-.", ":"]
    markers = ["o", "s", "x", "^", "v", "D", "*", "P"]

    linestyle = linestyles[idx % len(linestyles)]
    marker = markers[idx % len(markers)]
    linewidth = 2.0

    if method == "vanilla":
        linewidth = 3.5
        linestyle = "--"
        marker = "x"

    elif method == "ssc":
        linewidth = 2.5
        marker = "o"

    elif method == "adaptive_ssc":
        linewidth = 2.5
        marker = "s"

    plt.plot(
        y,
        label=label,
        linewidth=linewidth,
        linestyle=linestyle,
        marker=marker,
        markersize=4,
        markevery=markevery,
    )


def summarize_sweep_results(results, out_dir="toy_target_shift_plots", filename="summary.csv"):
    import os
    import csv
    import numpy as np

    os.makedirs(out_dir, exist_ok=True)

    rows = []

    for key, hist in results.items():
        rmse = np.asarray(hist["normalized_rmse"], dtype=float)
        mse = np.asarray(hist["mse"], dtype=float)

        row = {
            "key": key,
            "method": hist["method"],
            "label": hist["label"],
            "alpha": hist.get("alpha", None),
            "eta": hist.get("eta", None),
            "eta_max": hist.get("eta_max", None),
            "p": hist.get("p", None),
            "tau": hist.get("tau", None),
            "final_mse": float(mse[-1]),
            "min_mse": float(np.min(mse)),
            "auc_mse": float(np.mean(mse)),
            "final_normalized_rmse": float(rmse[-1]),
            "min_normalized_rmse": float(np.min(rmse)),
            "auc_normalized_rmse": float(np.mean(rmse)),
            "final_mean_eta": float(hist["mean_eta"][-1]),
            "max_mean_eta": float(np.max(hist["mean_eta"])),
            "final_mean_abs_shift": float(hist["mean_abs_shift"][-1]),
            "final_mean_abs_delta": float(hist["mean_abs_delta"][-1]),
            "final_rms_delta": float(hist["rms_delta"][-1]),
            "final_max_abs_delta": float(hist["max_abs_delta"][-1]),
        }

        rows.append(row)

    rows = sorted(rows, key=lambda r: r["auc_normalized_rmse"])

    path = os.path.join(out_dir, filename)

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("Saved sweep summary to:", path)

    print("\nTop configurations by normalized RMSE AUC:")
    for r in rows[:10]:
        print(
            f"{r['label']} | "
            f"final normalized RMSE={r['final_normalized_rmse']:.6g} | "
            f"AUC normalized RMSE={r['auc_normalized_rmse']:.6g} | "
            f"max eta={r['max_mean_eta']:.6g}"
        )

    return rows


def select_best_by_method(results, metric="final_mse"):
    import numpy as np

    best = {}

    for key, hist in results.items():
        method = hist["method"]
        mse = np.array(hist["mse"])

        if metric == "final_mse":
            score = mse[-1]
        elif metric == "min_mse":
            score = np.min(mse)
        elif metric == "auc_mse":
            score = np.mean(mse)
        else:
            raise ValueError(f"Unknown metric: {metric}")

        if method not in best:
            best[method] = (score, key, hist)
        else:
            old_score = best[method][0]
            if score < old_score:
                best[method] = (score, key, hist)

    return {key: hist for score, key, hist in best.values()}


def plot_chain_results(results, v_true, title, out_dir="toy_target_shift_plots", show=False):
    import os
    import numpy as np
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    prefix = title.lower().replace(" ", "_").replace(":", "").replace("/", "_")

    # ------------------------------------------------------------
    # 1. MSE for all configurations
    # ------------------------------------------------------------
    plt.figure(figsize=(10, 6))

    for idx, (key, hist) in enumerate(results.items()):
        plot_curve(
            hist["mse"],
            label=hist["label"],
            idx=idx,
            method=hist["method"],
        )

    plt.xlabel("Episode")
    plt.ylabel("Value MSE")
    plt.title(title + ": MSE hyperparameter sweep")
    plt.legend(fontsize=8)
    plt.grid(True)

    path = os.path.join(out_dir, f"{prefix}_mse_sweep.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()

    # ------------------------------------------------------------
    # 2. Aggregate alignment
    # ------------------------------------------------------------
    plt.figure(figsize=(10, 6))

    for idx, (key, hist) in enumerate(results.items()):
        plot_curve(
            hist["aggregate_Abar"],
            label=hist["label"],
            idx=idx,
            method=hist["method"],
        )

    plt.axhline(0.0, linestyle="--", linewidth=1.5)
    plt.xlabel("Episode")
    plt.ylabel(r"$\sum_t X_t / \sum_t Y_t$")
    plt.title(title + ": aggregate normalized alignment")
    plt.legend(fontsize=8)
    plt.grid(True)

    path = os.path.join(out_dir, f"{prefix}_aggregate_alignment_sweep.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()

    # ------------------------------------------------------------
    # 3. Mean gating coefficient
    # ------------------------------------------------------------
    plt.figure(figsize=(10, 6))

    for idx, (key, hist) in enumerate(results.items()):
        plot_curve(
            hist["mean_eta"],
            label=hist["label"],
            idx=idx,
            method=hist["method"],
        )

    plt.xlabel("Episode")
    plt.ylabel(r"Mean $c$")
    plt.title(title + ": gating coefficient")
    plt.legend(fontsize=8)
    plt.grid(True)

    path = os.path.join(out_dir, f"{prefix}_mean_eta_sweep.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()

    # ------------------------------------------------------------
    # 4. Mean absolute induced shift
    # ------------------------------------------------------------
    plt.figure(figsize=(10, 6))

    for idx, (key, hist) in enumerate(results.items()):
        plot_curve(
            hist["mean_abs_shift"],
            label=hist["label"],
            idx=idx,
            method=hist["method"],
        )

    plt.xlabel("Episode")
    plt.ylabel(r"Mean $|x_{t+1}^{\top}\Delta w_t|$")
    plt.title(title + ": induced next-state shift")
    plt.legend(fontsize=8)
    plt.grid(True)

    path = os.path.join(out_dir, f"{prefix}_mean_abs_shift_sweep.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()

    # ------------------------------------------------------------
    # 5. Final values: only best config per method
    # ------------------------------------------------------------
    best_by_method = select_best_by_method(results, metric="final_mse")

    states = np.arange(len(v_true))

    plt.figure(figsize=(10, 6))

    plt.plot(
        states,
        v_true,
        label="True value",
        linewidth=5,
        linestyle=":",
    )

    for idx, (key, hist) in enumerate(best_by_method.items()):
        plt.plot(
            states,
            hist["final_values"],
            label="Best " + hist["label"],
            linewidth=2.5,
            marker=["o", "s", "x", "^", "D"][idx % 5],
        )

    plt.xlabel("State")
    plt.ylabel("Value")
    plt.title(title + ": final values, best config per method")
    plt.legend(fontsize=8)
    plt.grid(True)

    path = os.path.join(out_dir, f"{prefix}_final_values_best_by_method.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()

    print("Saved tuning plots to:", out_dir)

    #################
    # ------------------------------------------------------------
# TD-error diagnostics
# ------------------------------------------------------------

    # Mean absolute TD error
    plt.figure(figsize=(10, 6))

    for idx, (key, hist) in enumerate(results.items()):
        plot_curve(
            hist["mean_abs_delta"],
            label=hist["label"],
            idx=idx,
            method=hist["method"],
        )

    plt.xlabel("Episode")
    plt.ylabel(r"Mean $|\delta_t|$")
    plt.title(title + ": mean absolute TD error")
    plt.legend(fontsize=8)
    plt.grid(True)

    path = os.path.join(out_dir, f"{prefix}_mean_abs_td_error.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


    # RMS TD error
    plt.figure(figsize=(10, 6))

    for idx, (key, hist) in enumerate(results.items()):
        plot_curve(
            hist["rms_delta"],
            label=hist["label"],
            idx=idx,
            method=hist["method"],
        )

    plt.xlabel("Episode")
    plt.ylabel(r"RMS TD error")
    plt.title(title + ": RMS TD error")
    plt.legend(fontsize=8)
    plt.grid(True)

    path = os.path.join(out_dir, f"{prefix}_rms_td_error.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


    # Terminal-state TD error
    plt.figure(figsize=(10, 6))

    for idx, (key, hist) in enumerate(results.items()):
        plot_curve(
            hist["terminal_delta"],
            label=hist["label"],
            idx=idx,
            method=hist["method"],
        )

    plt.axhline(0.0, linestyle="--", linewidth=1.5)
    plt.xlabel("Episode")
    plt.ylabel(r"$\delta_{N-1}$")
    plt.title(title + ": terminal-state TD error")
    plt.legend(fontsize=8)
    plt.grid(True)

    path = os.path.join(out_dir, f"{prefix}_terminal_td_error.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()

    ###################
    # ------------------------------------------------------------
# Final TD errors by state: best config per method
# ------------------------------------------------------------
    best_by_method = select_best_by_method(results, metric="final_mse")
    states = np.arange(len(v_true))

    plt.figure(figsize=(10, 6))

    for idx, (key, hist) in enumerate(best_by_method.items()):
        plt.plot(
            states,
            hist["final_td_errors"],
            label="Best " + hist["label"],
            linewidth=2.5,
            marker=["o", "s", "x", "^", "D"][idx % 5],
        )

    plt.axhline(0.0, linestyle="--", linewidth=1.5)
    plt.xlabel("State")
    plt.ylabel(r"Final TD error $\delta(s)$")
    plt.title(title + ": final TD error by state")
    plt.legend(fontsize=8)
    plt.grid(True)

    path = os.path.join(out_dir, f"{prefix}_final_td_errors_by_state.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


def plot_td_errors(results, title, out_dir="toy_target_shift_plots", show=False):
    import os
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    prefix = title.lower().replace(" ", "_").replace(":", "").replace("/", "_")

    # TD errors
    plt.figure()
    plt.plot(results["vanilla"]["delta0"], label=r"Vanilla $\delta_0$")
    plt.plot(results["vanilla"]["delta1"], label=r"Vanilla $\delta_1$")
    
    plt.plot(results["gated"]["delta0"], linestyle="--", label=r"Gated $\delta_0$")
    plt.plot(results["gated"]["delta1"], linestyle="--", label=r"Gated $\delta_1$")
    
    plt.plot(results["tdnots"]["delta0"], linestyle="dashdot", label=r"TDnots $\delta_0$")
    plt.plot(results["tdnots"]["delta1"], linestyle="dashdot", label=r"TDnots $\delta_1$")
    
    plt.axhline(0.0, linestyle="--")
    plt.xlabel("Episode")
    plt.ylabel("TD error")
    plt.title(title + ": TD errors")
    plt.legend()
    plt.grid(True)

    path = os.path.join(out_dir, f"{prefix}_td_errors.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()

    # Product delta0 * delta1
    plt.figure()
    plt.plot(results["vanilla"]["delta0_delta1"], label=r"Vanilla $\delta_0\delta_1$")
    plt.plot(results["gated"]["delta0_delta1"], label=r"Gated $\delta_0\delta_1$")
    plt.plot(results["tdnots"]["delta0_delta1"], label=r"TDnots $\delta_0\delta_1$")
    plt.axhline(0.0, linestyle="--")
    plt.xlabel("Episode")
    plt.ylabel(r"$\delta_0\delta_1$")
    plt.title(title + ": TD-error product")
    plt.legend()
    plt.grid(True)

    path = os.path.join(out_dir, f"{prefix}_td_error_product.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()

    # Magnitude-aware alignment
    plt.figure()
    plt.plot(results["vanilla"]["signed_alignment_raw"], label="Vanilla raw alignment")
    plt.plot(results["gated"]["signed_alignment_raw"], label="Gated raw alignment")
    plt.plot(results["tdnots"]["signed_alignment_raw"], label="TDnots raw alignment")
    plt.axhline(0.0, linestyle="--")
    plt.xlabel("Episode")
    plt.ylabel(r"$\delta_0\delta_1 \cos(x_0,x_1)$")
    plt.title(title + ": magnitude-aware alignment")
    plt.legend()
    plt.grid(True)

    path = os.path.join(out_dir, f"{prefix}_raw_alignment.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()

    print("Saved TD diagnostic plots to:", out_dir)



    # Plotting functions for the chain experiments.

# def plot_chain_results(results, v_true, title, out_dir="ToyChain_target_shift_plots", show=False):

#     os.makedirs(out_dir, exist_ok=True)
#     prefix = title.lower().replace(" ", "_").replace(":", "").replace("/", "_")

#     # 1. MSE
#     plt.figure()
#     plt.plot(results["vanilla"]["mse"], label="Vanilla TD")
#     plt.plot(results["gated"]["mse"], label="Gated target-shift TD")
#     plt.plot(results["tdnots"]["mse"], label="TDnots")
#     plt.xlabel("Episode")
#     plt.ylabel("Value MSE")
#     plt.title(title + ": MSE")
#     plt.legend()
#     plt.grid(True)

#     path = os.path.join(out_dir, f"{prefix}_mse.png")
#     plt.savefig(path, dpi=300, bbox_inches="tight")
#     if show:
#         plt.show()
#     plt.close()

#     # 2. Mean alignment
#     plt.figure()
#     plt.plot(results["vanilla"]["mean_Abar"], label="Vanilla TD")
#     plt.plot(results["gated"]["mean_Abar"], label="Gated target-shift TD")
#     plt.plot(results["tdnots"]["mean_Abar"], label="TDnots")
#     plt.axhline(0.0, linestyle="--")
#     plt.xlabel("Episode")
#     plt.ylabel(r"Mean $\bar{A}_t$")
#     plt.title(title + ": mean target-shift alignment")
#     plt.legend()
#     plt.grid(True)

#     path = os.path.join(out_dir, f"{prefix}_mean_alignment.png")
#     plt.savefig(path, dpi=300, bbox_inches="tight")
#     if show:
#         plt.show()
#     plt.close()

#     # 3. Fraction positive alignment
#     plt.figure()
#     plt.plot(results["vanilla"]["frac_positive_Abar"], label="Vanilla TD")
#     plt.plot(results["gated"]["frac_positive_Abar"], label="Gated target-shift TD")
#     plt.plot(results["tdnots"]["frac_positive_Abar"], label="TDnots")
#     plt.xlabel("Episode")
#     plt.ylabel(r"Fraction with $\bar{A}_t>0$")
#     plt.title(title + ": fraction of helpful local target shifts")
#     plt.legend()
#     plt.grid(True)

#     path = os.path.join(out_dir, f"{prefix}_frac_positive_alignment.png")
#     plt.savefig(path, dpi=300, bbox_inches="tight")
#     if show:
#         plt.show()
#     plt.close()

#     # 4. Mean induced shift
#     plt.figure()
#     plt.plot(results["vanilla"]["mean_abs_shift"], label="Vanilla TD")
#     plt.plot(results["gated"]["mean_abs_shift"], label="Gated target-shift TD")
#     plt.plot(results["tdnots"]["mean_abs_shift"], label="TDnots")
#     plt.xlabel("Episode")
#     plt.ylabel(r"Mean $|x_{t+1}^{\top}\Delta w_t|$")
#     plt.title(title + ": mean absolute induced next-state shift")
#     plt.legend()
#     plt.grid(True)

#     path = os.path.join(out_dir, f"{prefix}_mean_abs_shift.png")
#     plt.savefig(path, dpi=300, bbox_inches="tight")
#     if show:
#         plt.show()
#     plt.close()

#     # 5. Final value estimates
#     states = np.arange(len(v_true))

#     plt.figure()
#     plt.plot(states, v_true, label="True value", linewidth=3)
#     plt.plot(states, results["vanilla"]["final_values"], label="Vanilla TD")
#     plt.plot(states, results["gated"]["final_values"], label="Gated target-shift TD")
#     plt.plot(states, results["tdnots"]["final_values"], label="TDnots")
#     plt.xlabel("State")
#     plt.ylabel("Value")
#     plt.title(title + ": final value estimates")
#     plt.legend()
#     plt.grid(True)

#     path = os.path.join(out_dir, f"{prefix}_final_values.png")
#     plt.savefig(path, dpi=300, bbox_inches="tight")
#     if show:
#         plt.show()
#     plt.close()

#     print("Saved chain plots to:", out_dir)

# def plot_chain_results(results, v_true, title, out_dir="toy_target_shift_plots", show=False):
#     import os
#     import numpy as np
#     import matplotlib.pyplot as plt

#     os.makedirs(out_dir, exist_ok=True)
#     prefix = title.lower().replace(" ", "_").replace(":", "").replace("/", "_")

#     # ------------------------------------------------------------
#     # 1. MSE for all configurations
#     # ------------------------------------------------------------
#     plt.figure(figsize=(10, 6))

#     for idx, (key, hist) in enumerate(results.items()):
#         plot_curve(
#             hist["mse"],
#             label=hist["label"],
#             idx=idx,
#             method=hist["method"],
#         )

#     plt.xlabel("Episode")
#     plt.ylabel("Value MSE")
#     plt.title(title + ": MSE")
#     plt.legend(fontsize=8)
#     plt.grid(True)

#     path = os.path.join(out_dir, f"{prefix}_mse.png")
#     plt.savefig(path, dpi=300, bbox_inches="tight")
#     if show:
#         plt.show()
#     plt.close()

#     # ------------------------------------------------------------
#     # 2. Aggregate alignment
#     # ------------------------------------------------------------
#     plt.figure(figsize=(10, 6))

#     for idx, (key, hist) in enumerate(results.items()):
#         plot_curve(
#             hist["aggregate_Abar"],
#             label=hist["label"],
#             idx=idx,
#             method=hist["method"],
#         )

#     plt.axhline(0.0, linestyle="--", linewidth=1.5)
#     plt.xlabel("Episode")
#     plt.ylabel(r"$\sum_t X_t / \sum_t Y_t$")
#     plt.title(title + ": aggregate normalized alignment")
#     plt.legend(fontsize=8)
#     plt.grid(True)

#     path = os.path.join(out_dir, f"{prefix}_aggregate_alignment.png")
#     plt.savefig(path, dpi=300, bbox_inches="tight")
#     if show:
#         plt.show()
#     plt.close()

#     # ------------------------------------------------------------
#     # 3. Mean gating coefficient
#     # ------------------------------------------------------------
#     plt.figure(figsize=(10, 6))

#     for idx, (key, hist) in enumerate(results.items()):
#         plot_curve(
#             hist["mean_eta"],
#             label=hist["label"],
#             idx=idx,
#             method=hist["method"],
#         )

#     plt.xlabel("Episode")
#     plt.ylabel(r"Mean $c$")
#     plt.title(title + ": gating coefficient")
#     plt.legend(fontsize=8)
#     plt.grid(True)

#     path = os.path.join(out_dir, f"{prefix}_mean_eta.png")
#     plt.savefig(path, dpi=300, bbox_inches="tight")
#     if show:
#         plt.show()
#     plt.close()

#     # ------------------------------------------------------------
#     # 4. Mean absolute induced shift
#     # ------------------------------------------------------------
#     plt.figure(figsize=(10, 6))

#     for idx, (key, hist) in enumerate(results.items()):
#         plot_curve(
#             hist["mean_abs_shift"],
#             label=hist["label"],
#             idx=idx,
#             method=hist["method"],
#         )

#     plt.xlabel("Episode")
#     plt.ylabel(r"Mean $|x_{t+1}^{\top}\Delta w_t|$")
#     plt.title(title + ": induced next-state shift")
#     plt.legend(fontsize=8)
#     plt.grid(True)

#     path = os.path.join(out_dir, f"{prefix}_mean_abs_shift.png")
#     plt.savefig(path, dpi=300, bbox_inches="tight")
#     if show:
#         plt.show()
#     plt.close()

#     # ------------------------------------------------------------
#     # 5. Final values: best config per method
#     # ------------------------------------------------------------
#     best_by_method = select_best_by_method(results, metric="final_mse")
#     states = np.arange(len(v_true))

#     plt.figure(figsize=(10, 6))

#     plt.plot(
#         states,
#         v_true,
#         label="True value",
#         linewidth=5,
#         linestyle=":",
#     )

#     for idx, (key, hist) in enumerate(best_by_method.items()):
#         plt.plot(
#             states,
#             hist["final_values"],
#             label="Best " + hist["label"],
#             linewidth=2.5,
#             marker=["o", "s", "x", "^", "D"][idx % 5],
#         )

#     plt.xlabel("State")
#     plt.ylabel("Value")
#     plt.title(title + ": final values, best config per method")
#     plt.legend(fontsize=8)
#     plt.grid(True)

#     path = os.path.join(out_dir, f"{prefix}_final_values_best_by_method.png")
#     plt.savefig(path, dpi=300, bbox_inches="tight")
#     if show:
#         plt.show()
#     plt.close()

#     print("Saved plots to:", out_dir)

# Independent random initialization around a sampled center.
# 
def initialize_weights_from_random_values(X, init_scale=1.0, seed=0):
    """
    Creates approximately independent centered random initial values over states.

    Desired:
        v_init[s] ~ N(0, init_scale^2)

    Then fit:
        w_init = argmin_w ||X w - v_init||^2

    Because we are using linear FA, exact independent values may not be representable.
    """
    rng = np.random.default_rng(seed)

    num_states = X.shape[0]

    # Random centered desired state values
    v_init = rng.normal(loc=0.0, scale=init_scale, size=num_states)
    v_init = v_init - np.mean(v_init)

    # Least-squares fit to find compatible linear weights
    w_init, *_ = np.linalg.lstsq(X, v_init, rcond=None)

    # Actual represented initial values
    v_init_hat = X @ w_init

    init_fit_mse = np.mean((v_init_hat - v_init) ** 2)

    return w_init, v_init, v_init_hat, init_fit_mse


def initialize_weights_from_manual_values(X, values):
    """
    Fit linear weights so that X @ w approximately matches manually chosen initial values.
    """
    values = np.asarray(values, dtype=float)

    if len(values) != X.shape[0]:
        raise ValueError(f"values length {len(values)} must equal num_states {X.shape[0]}")

    w_init, *_ = np.linalg.lstsq(X, values, rcond=None)
    v_init_actual = X @ w_init
    init_fit_mse = np.mean((v_init_actual - values) ** 2)

    return w_init, values, v_init_actual, init_fit_mse

def alignment_num_den(delta_t, delta_next, x_t, x_next, eps=1e-8):

    dot = np.dot(x_t, x_next)
    norm_t = np.linalg.norm(x_t)
    norm_next = np.linalg.norm(x_next)

    numerator = delta_t * delta_next * dot

    denominator = (
        (abs(delta_t) + eps)
        * (abs(delta_next) + eps)
        * (norm_t + eps)
        * (norm_next + eps)
    )

    return numerator, denominator


# SSC-TD updates

def ssc_td_update(delta_t, x_t, x_next, alpha, eta, eps=1e-8):
    """
    SSC-TD update.

        Delta w =
            alpha * delta_t / (1 - eta * rho^2)
            * (x_t - eta * (x_t^T x_next / ||x_next||^2) x_next)

    eta = 0 gives vanilla TD.
    eta close to 1 suppresses successor shift.
    """

    dot = np.dot(x_t, x_next)

    norm_t_sq = np.dot(x_t, x_t)
    norm_next_sq = np.dot(x_next, x_next)

    if norm_next_sq <= eps or norm_t_sq <= eps:
        delta_w = alpha * delta_t * x_t
        rho = 0.0
        denom = 1.0
        return delta_w, rho, denom

    rho = dot / (np.sqrt(norm_t_sq * norm_next_sq) + eps)

    denom = 1.0 - eta * (rho ** 2)

    if abs(denom) < eps:
        denom = eps if denom >= 0 else -eps

    projected_direction = x_t - eta * (dot / (norm_next_sq + eps)) * x_next

    delta_w = (alpha * delta_t / denom) * projected_direction

    return delta_w, rho, denom


def adaptive_ssc_eta_update(z_bar, u_bar, z_t, eta_max, tau, p, eps=1e-8):
    """
    Adaptive SSC-TD eta update.

        z_bar <- (1 - tau) z_bar + tau z_t
        u_bar <- (1 - tau) u_bar + tau |z_t|

        eta = eta_max * (max(0, -z_bar) / u_bar)^p

    z_t > 0 means successor shift helps.
    z_t < 0 means successor shift harms.
    """

    z_bar = (1.0 - tau) * z_bar + tau * z_t
    u_bar = (1.0 - tau) * u_bar + tau * abs(z_t)

    if u_bar <= eps:
        eta = 0.0
    else:
        ratio = max(0.0, -z_bar) / (u_bar + eps)
        ratio = np.clip(ratio, 0.0, 1.0)
        eta = eta_max * (ratio ** p)

    return eta, z_bar, u_bar

def circular_initial_values(num_states, pattern):
    """
    Initial value patterns from Section 6.2.

    Since rewards are zero, V_true = 0, so V_w0 itself is the value error.
    """

    i = np.arange(num_states)

    if pattern == "aligned":
        values = np.ones(num_states)

    elif pattern == "alternating":
        values = (-1.0) ** i

    elif pattern == "changing":
        values = 1.0 + 0.1 * np.cos(3.0 * np.pi * i / 5.0)  # Mixed initial values.

    else:
        raise ValueError(f"Unknown initial pattern: {pattern}")

    return values.astype(float)






def plot_section_6_2_grid(
    results_by_pattern,
    out_dir="Section6_2_circular_results",
    filename="section_6_2_circular",
    max_episode=None,
    xtick_step=100,
    show=False,
):
    """
    Clean 2x3 paper figure.

    Columns:
        aligned, alternating, changing

    Rows:
        normalized value RMSE, log-y
        adaptive eta

    Saves:
        PNG and PDF.
    """

    import os
    import numpy as np
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)

    pattern_order = ["aligned", "alternating", "changing"]
    pattern_titles = {
        "aligned": "Aligned",
        "alternating": "Alternating",
        "changing": "Changing",
    }

    # Important for paper PDFs: keeps text editable/vectorized.
    plt.rcParams.update({
        "font.size": PAPER_STYLE["font_size"],
        "axes.titlesize": PAPER_STYLE["title_size"],
        "axes.labelsize": PAPER_STYLE["label_size"],
        "xtick.labelsize": PAPER_STYLE["tick_size"],
        "ytick.labelsize": PAPER_STYLE["tick_size"],
        "legend.fontsize": PAPER_STYLE["legend_size"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(
        nrows=2,
        ncols=3,
        figsize=(13.5, 7.0),   # bigger than before
        sharex=True,
    )

    eps_plot = 1e-12

    for col, pattern in enumerate(pattern_order):
        results = results_by_pattern[pattern]

        ax_err = axes[0, col]
        ax_eta = axes[1, col]

        #for key, hist in results.items():
        for key, hist in iter_results_in_plot_order(results):
            method = hist["method"]

            if method not in ALGO_STYLES:
                continue

            style = ALGO_STYLES[method]

            # x_err, y_err = make_plot_series(
            #     hist,
            #     field="normalized_rmse",
            #     initial_value=1.0,
            #     max_episode=max_episode,
            # )

            # x_eta, y_eta = make_plot_series(
            #     hist,
            #     field="mean_eta",
            #     initial_value=0.0,
            #     max_episode=max_episode,
            # )
            x_err, y_err = get_exact_history_series(
                hist,
                field="normalized_rmse",
                max_episode=max_episode,
            )
            eta_field = "episode_start_eta" if hist["method"] == "adaptive_ssc" else "mean_eta"

            x_eta, y_eta = get_exact_history_series(
                hist,
                field=eta_field,
                max_episode=max_episode,
            )

            y_err = np.maximum(y_err, eps_plot)


            # ax_err.plot(
            #     x_err,
            #     y_err,
            #     color=style["color"],
            #     linestyle=style["linestyle"],
            #     linewidth=style["linewidth"],
            #     marker=style.get("marker", None),
            #     markersize=style.get("markersize", 0),
            #     label=style["label"],
            # )
            ax_err.plot(
                x_err,
                y_err,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=style["linewidth"],
                marker=style.get("marker", None),
                markersize=style.get("markersize", 0),
                label=style["label"],
                markevery=style.get("markevery", None),
                                zorder=style.get("zorder", 2),
                clip_on=False,
            )
            # ax_eta.plot(
            #     x_eta,
            #     y_eta,
            #     color=style["color"],
            #     linestyle=style["linestyle"],
            #     linewidth=style["linewidth"],
            #     marker=style.get("marker", None),
            #     markersize=style.get("markersize", 0),
            #     label=style["label"],
            # )
            # ax_eta.step(
            #     x_eta,
            #     y_eta,
            #     where="post",
            #     color=style["color"],
            #     linestyle=style["linestyle"],
            #     linewidth=style["linewidth"],
            #     label=style["label"],
            # )
            ax_eta.plot(
                x_eta,
                y_eta,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=style["linewidth"],
                marker=style.get("marker", None),
                markersize=style.get("markersize", 0),
                label=style["label"],
                markevery=style.get("markevery", None),
                                zorder=style.get("zorder", 2),
                clip_on=False,
            )
        # Short column title only.
        ax_err.set_title(pattern_titles[pattern], fontsize=PAPER_STYLE["title_size"], pad=8)

        # Log-y scale for normalized value error.
        ax_err.set_yscale("log")

        # Remove messy minor log tick labels.
        ax_err.tick_params(axis="y", which="minor", labelleft=False)

        # Clean axes.
        clean_axis(ax_err, tick_fontsize=PAPER_STYLE["tick_size"])
        clean_axis(ax_eta, tick_fontsize=PAPER_STYLE["tick_size"])

        # No x-axis tick labels on top row.
        ax_err.tick_params(labelbottom=False)

        # Sparse x ticks.
        #xmax = x[-1]
        xmax = max(x_err[-1], x_eta[-1])
        xticks = np.arange(0, xmax + 1, xtick_step)
        ax_eta.set_xticks(xticks)

        # Eta scale.
        #ax_eta.set_ylim(-0.03, 0.95)
        ax_eta.set_ylim(-0.06, 0.95)

        # Only first column has y-axis labels.
        if col == 0:
            ax_err.set_ylabel("Normalized RMSE", fontsize=PAPER_STYLE["label_size"])
            ax_eta.set_ylabel(r"Adaptive $\eta$", fontsize=PAPER_STYLE["label_size"])
        else:
            ax_err.set_ylabel("")
            ax_eta.set_ylabel("")
            ax_err.tick_params(labelleft=False)
            ax_eta.tick_params(labelleft=False)

    # One shared x-axis label only.
    #fig.supxlabel("Episode", fontsize=PAPER_STYLE["label_size"], y=0.035)
    # One shared x-axis label only.
# Compatible with older matplotlib versions.
    fig.text(
        0.5,
        0.035,
        "Episode",
        ha="center",
        va="center",
        fontsize=PAPER_STYLE["label_size"],
    )

    # Legend only on lower-right plot.
    handles, labels = axes[1, 2].get_legend_handles_labels()
    axes[1, 2].legend(
        handles,
        labels,
        fontsize=PAPER_STYLE["legend_size"],
        frameon=False,
        loc="best",
        handlelength=2.6,
    )

    # Remove legends from all other subplots.
    for r in range(2):
        for c in range(3):
            if not (r == 1 and c == 2):
                leg = axes[r, c].get_legend()
                if leg is not None:
                    leg.remove()

    # Spacing tuned for large fonts.
    plt.subplots_adjust(
        left=0.08,
        right=0.99,
        bottom=0.12,
        top=0.91,
        wspace=0.16,
        hspace=0.16,
    )

    png_path = os.path.join(out_dir, filename + ".png")
    pdf_path = os.path.join(out_dir, filename + ".pdf")

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")

    if show:
        plt.show()

    plt.close(fig)

    print("Saved PNG:", png_path)
    print("Saved PDF:", pdf_path)



# Earlier plotting variant
# def plot_section_6_2_results(
#     results,
#     title,
#     out_dir="Section6_2_circular_results",
#     show=False,
# ):
#     import os
#     import numpy as np
#     import matplotlib.pyplot as plt

#     os.makedirs(out_dir, exist_ok=True)
#     prefix = title.lower().replace(" ", "_").replace(":", "").replace("/", "_")

#     # ------------------------------------------------------------
#     # 1. Normalized value error
#     # ------------------------------------------------------------
#     # plt.figure(figsize=(10, 6))

#     # for idx, (key, hist) in enumerate(results.items()):
#     #     plot_curve(
#     #         hist["normalized_rmse"],
#     #         label=hist["label"],
#     #         idx=idx,
#     #         method=hist["method"],
#     #     )

#     # plt.axhline(1.0, linestyle="--", linewidth=1.5)
#     # plt.xlabel("Episode")
#     # plt.ylabel("Normalized value Error")
#     # plt.title(title + ": normalized value error")
#     # plt.legend(fontsize=8)
#     # plt.grid(True)

#     # path = os.path.join(out_dir, f"{prefix}_normalized_value_error.png")
#     # plt.savefig(path, dpi=300, bbox_inches="tight")
#     # if show:
#     #     plt.show()
#     # plt.close()

# # ------------------------------------------------------------
# # 1. Normalized value error, log-y scale
# # ------------------------------------------------------------
#     plt.figure(figsize=(10, 6))

#     eps_plot = 1e-12

#     for idx, (key, hist) in enumerate(results.items()):
#         y = np.asarray(hist["normalized_rmse"], dtype=float)

#         # Log scale cannot plot exact zero.
#         # This only affects visualization, not the stored data.
#         y_plot = np.maximum(y, eps_plot)

#         plot_curve(
#             y_plot,
#             label=hist["label"],
#             idx=idx,
#             method=hist["method"],
#         )

#     plt.axhline(1.0, linestyle="--", linewidth=1.5)

#     plt.yscale("log")

#     plt.xlabel("Episode")
#     plt.ylabel("Normalized value error, log scale")
#     plt.title(title + ": normalized value error")
#     plt.legend(fontsize=8)
#     plt.grid(True, which="both")

#     path = os.path.join(out_dir, f"{prefix}_normalized_value_error_logy.png")
#     plt.savefig(path, dpi=300, bbox_inches="tight")

#     if show:
#         plt.show()

#     plt.close()
    
#     # ------------------------------------------------------------
#     # 2. Adaptive eta
#     # ------------------------------------------------------------
#     plt.figure(figsize=(10, 6))

#     for idx, (key, hist) in enumerate(results.items()):
#         plot_curve(
#             hist["mean_eta"],
#             label=hist["label"],
#             idx=idx,
#             method=hist["method"],
#         )

#     plt.xlabel("Episode")
#     plt.ylabel(r"Adaptive $\eta$")
#     plt.title(title + ": suppression strength")
#     plt.legend(fontsize=8)
#     plt.grid(True)

#     path = os.path.join(out_dir, f"{prefix}_adaptive_eta.png")
#     plt.savefig(path, dpi=300, bbox_inches="tight")
#     if show:
#         plt.show()
#     plt.close()

#     # ------------------------------------------------------------
#     # 3. Final values
#     # ------------------------------------------------------------
#     states = np.arange(len(next(iter(results.values()))["final_values"]))

#     plt.figure(figsize=(10, 6))

#     for idx, (key, hist) in enumerate(results.items()):
#         plt.plot(
#             states,
#             hist["final_values"],
#             label=hist["label"],
#             linewidth=2.5,
#             marker=["o", "s", "x", "^", "D"][idx % 5],
#         )

#     plt.axhline(0.0, linestyle="--", linewidth=1.5)
#     plt.xlabel("State")
#     plt.ylabel("Final value estimate")
#     plt.title(title + ": final values")
#     plt.legend(fontsize=8)
#     plt.grid(True)

#     path = os.path.join(out_dir, f"{prefix}_final_values.png")
#     plt.savefig(path, dpi=300, bbox_inches="tight")
#     if show:
#         plt.show()
#     plt.close()

#     print("Saved Section 6.2 plots to:", out_dir)

if __name__ == "__main__":
    
    # Two-state MDPs with different or similar state values.

    # Case 1: harmful target shift. / States are strategically so different ==> different in valye functions

    # s0 and s1 have similar features, but TD errors delta0 and delta1 have opposite signs initially.
    
#     harmful_results, harmful_true = run_toy(
#         num_episodes=40000,
#         alpha=0.05,
#         gamma=0.9,
#         eps_feature=0.05,
#         lam=20.0,
#             eta_tdnots=0.5,
#         r0=1.0,
#         r1=-1.0,
#     )

#     print("Harmful-shift case true values:", harmful_true)
#     print("Final vanilla V0, V1:",
#           harmful_results["vanilla"]["v0"][-1],
#           harmful_results["vanilla"]["v1"][-1])
#     print("Final gated V0, V1:",
#           harmful_results["gated"]["v0"][-1],
#           harmful_results["gated"]["v1"][-1])
#     print("Initial gated Abar:",
#           harmful_results["gated"]["Abar"][0])
#     print("Initial gated c:",
#           harmful_results["gated"]["c"][0])

#     plot_results(harmful_results, harmful_true, "Harmful target-shift Plots","Harmful target-shift case",False)
#     plot_td_errors(
#     harmful_results,
#     "Harmful target-shift plots",
#     out_dir="toy_target_shift_plots_td_error",
#     show=False
# )
#     # Case 2: helpful/aligned target shift.
#     # With r1 = +1, both initial TD errors are positive. Their signs may change later.
#     helpful_results, helpful_true = run_toy(
#         num_episodes=1000,
#         alpha=0.05,
#         gamma=0.9,
#         eps_feature=0.05,
#         lam=20.0,
#             eta_tdnots=0.5,
#         r0=1.0,
#         r1=1.0,
#     )

#     print("Helpful-shift case true values:", helpful_true)
#     print("Initial gated Abar:",
#           helpful_results["gated"]["Abar"][0])
#     print("Initial gated c:",
#           helpful_results["gated"]["c"][0])

#     plot_results(helpful_results, helpful_true, "Helpful target-shift plots","Helpful target-shift case",False)
    
#     plot_td_errors(
#     helpful_results,
#     "Helpful target-shift Plots",
#     out_dir="toy_target_shift_plots_td_error",
#     show=False
# )
#     # Case 3, helpful shift.

#     helpful_results, helpful_true = run_toy(
#         num_episodes=1000,
#         alpha=0.05,
#         gamma=0.9,
#         eps_feature=0.05,
#         lam=20.0,
#         eta_tdnots=0.5,
#         r0=0.1,
#         r1=1,
#     )

#     print("Helpful-shift case true values:", helpful_true)
#     print("Initial gated Abar:",
#           helpful_results["gated"]["Abar"][0])
#     print("Initial gated c:",
#           helpful_results["gated"]["c"][0])

#     plot_results(helpful_results, helpful_true, "Helpful target-shift plots #2","Helpful target-shift case",False)

#     plot_td_errors(
#     helpful_results,
#     "Helpful target-shift Plots",
#     out_dir="toy_target_shift_plots_td_error",
#     show=False
# )


#     # Case 4, helpful shift.

#     helpful_results, helpful_true = run_toy(
#         num_episodes=1000,
#         alpha=0.001,
#         gamma=0.9,
#         eps_feature=0.05,
#         lam=20.0,
#         eta_tdnots=0.5,
#         r0=0.1,
#         r1=1.5,
#     )

#     print("Helpful-shift case true values:", helpful_true)
#     print("Initial gated Abar:",
#           helpful_results["gated"]["Abar"][0])
#     print("Initial gated c:",
#           helpful_results["gated"]["c"][0])

#     plot_results(helpful_results, helpful_true, "Helpful target-shift plots #3","Helpful target-shift case",False)

#     plot_td_errors(
#     helpful_results,
#     "Helpful target-shift Plots",
#     out_dir="toy_target_shift_plots_td_error",
#     show=False
# )

# 20-state chain experiments


# Test whether target shift helps when the terminal transition is the only source of reward.
# Use zero initial weights to examine the effect of initialization.

    # chain_results, chain_true, chain_X = run_chain_mdp(
    #     num_states=20,
    #     num_episodes=5000,
    #     alpha=0.0001,
    #     gamma=0.99,
    #     num_tilings=8,
    #     tiles_per_tiling=4,
    #     lam=20.0,
    #     eta_tdnots=0.5,
    # )

    # plot_chain_results(
    #     chain_results,
    #     chain_true,
    #     title="20-state chain helpful target-shift",
    #     out_dir="ToyChain_target_shift_plots",
    #     show=False,
    # )

    # print("True values:")
    # print(chain_true)

    # print("Final MSE:")
    # print("Vanilla:", chain_results["vanilla"]["mse"][-1])
    # print("Gated:", chain_results["gated"]["mse"][-1])
    # print("TDnots:", chain_results["tdnots"]["mse"][-1])



# Independent initialization around a Gaussian sample.
#  
    # chain_results_random, chain_true, chain_X, init_info = run_chain_mdp(
    # num_states=20,
    # num_episodes=20000,
    # alpha=0.001,
    # gamma=0.99,
    # num_tilings=8,
    # tiles_per_tiling=8,
    # lam=20.0,
    # eta_tdnots=0.5,
    # init_mode="random_values",
    # init_scale=1.0,
    # seed=0,
    # )

    # plot_chain_results(
    #     chain_results_random,
    #     chain_true,
    #     title="20-state chain random centered initialization",
    #     out_dir="ToyChain_target_shift_plots_RandomInitialization",
    #     show=False,
    # )

    # Manually specified weights and values
    # chain_results_random, chain_true, chain_X, init_info = run_chain_mdp(
    # num_states=20,
    # num_episodes=20000,
    # alpha=0.001,
    # gamma=0.99,
    # num_tilings=8,
    # tiles_per_tiling=8,
    # lam=20.0,
    # eta_tdnots=0.5,
    # init_mode="manual_alternating",
    # init_scale=1.0,
    # seed=0,
    # )

    # plot_chain_results(
    #     chain_results_random,
    #     chain_true,
    #     title="20-state chain Manual initialization",
    #     out_dir="ToyChain_target_shift_plots_ManualInitialization",
    #     show=False,
    # )
    # One-hot features with a global feature
    
    # chain_results_global_alt, chain_true, chain_X, init_info_global_alt = run_chain_mdp(
    #     num_states=20,
    #     num_episodes=5000,
    #     alpha=0.001,
    #     gamma=0.99,
    #     lam=20.0, ##### 0.9----1 
    #     eta_tdnots=0.5,
    #     init_mode="manual_alternating",
    #     seed=0,
    #     feature_type="onehot_global",
    #     global_value=5.0,
    #     normalize_features=False,
    # )

    # plot_chain_results(
    #     chain_results_global_alt,
    #     chain_true,
    #     title="20-state chain one-hot plus global feature Manual init",
    #     out_dir="ToyChain_target_shift_plots_featureEffect",
    #     show=False,
    # )





################################################################

    # Helpful-shift setting with zero initial weights

#     method_configs = make_method_configs(
#     vanilla_alphas=(0.01, 0.001),
#     gated_alphas=(0.01, 0.001),
#     gated_lams=(5.0, 30.0),
#     tdnots_alphas=(0.01, 0.001),
#     tdnots_etas=(0.25, 0.5, 0.75),
# )

#     chain_results_tuned, chain_true, chain_X, init_info = run_chain_mdp(
#     num_states=20,
#     num_episodes=500,
#     gamma=0.99,
#     num_tilings=8,
#     tiles_per_tiling=8,
#     init_mode="zero",
#     seed=0,
#     feature_type="tile",
#     method_configs=method_configs,
# )

#     plot_chain_results(
#     chain_results_tuned,
#     chain_true,
#     title="20-state chain tile coding tuned",
#     out_dir="TunedChain_target_shift_plots_helpful",
#     show=False,
# )

#     summary_rows = summarize_sweep_results(
#     chain_results_tuned,
#     out_dir="TunedChain_shift_plots_helpful",
#     filename="summary.csv",
# )

# Independent initialization around a Gaussian sample.

#     method_configs = make_method_configs(
#     vanilla_alphas=(0.01, 0.001),
#     gated_alphas=(0.01, 0.001),
#     gated_lams=(5.0, 30.0 , 60),
#     tdnots_alphas=(0.01, 0.001),
#     tdnots_etas=(0.25, 0.5, 0.75),
# )

#     chain_results_tuned, chain_true, chain_X, init_info = run_chain_mdp(
#     num_states=20,
#     num_episodes=3000,
#     gamma=0.99,
#     num_tilings=8,
#     tiles_per_tiling=8,
#     init_mode="random_values",
#     seed=0,
#     feature_type="tile",
#     method_configs=method_configs,
# )

#     plot_chain_results(
#     chain_results_tuned,
#     chain_true,
#     title="20-state chain tile coding tuned",
#     out_dir="TunedChain_target_shift_plots_randweight",
#     show=False,
# )

#     summary_rows = summarize_sweep_results(
#     chain_results_tuned,
#     out_dir="TunedChain_shift_plots_randweight",
#     filename="summary.csv",
# )

# Manual adjustment

#     method_configs = make_method_configs(
#     vanilla_alphas=( 0.01, 0.001 , 0.0001),
#     gated_alphas=(0.01, 0.001 , 0.0001),
#     gated_eta_maxs = (0.1,0.25, 0.5, 0.75,0.99),
#     #gated_lams=(0.0001,0.1,1, 5.0, 10 , 20, 30.0 , 60 , 90 , 100),
#     tdnots_alphas=(0.01, 0.001, 0.0001),
#     tdnots_etas=(0.1 ,0.25, 0.5, 0.75,0.99),
# )

#     chain_results_tuned, chain_true, chain_X, init_info = run_chain_mdp(
#     num_states=20,
#     num_episodes=500,
#     gamma=0.99,
#     init_mode="zero",
#     seed=0,
#     feature_type="onehot_global",
#     method_configs=method_configs,
#      window_width=4,
# )

#     plot_chain_results(
#     chain_results_tuned,
#     chain_true,
#     title="20-state chain onehot_global coding tuned",
#     out_dir="TunedChain_target_shift_plots_randweight",
#     show=False,
# )

#     summary_rows = summarize_sweep_results(
#     chain_results_tuned,
#     out_dir="TunedChain_shift_plots_randweight",
#     filename="summary.csv",
# )



# Chain results

#     method_configs = make_method_configs(
#     vanilla_alphas=(0.01,0.0100),
#     gated_alphas=(0.01,0.01000),
#     gated_eta_maxs = (0.1 ,0.1),
#     #gated_lams=(0.0001,0.1,1, 5.0, 10 , 20, 30.0 , 60 , 90 , 100),
#     tdnots_alphas=(0.01,0.0100),
#     tdnots_etas=(0.1 , 0.1),
# )

#     chain_results_tuned, chain_true, chain_X, init_info = run_chain_mdp(
#     num_states=20,
#     num_episodes=500,
#     gamma=0.99,
#     init_mode="zero",
#     seed=10,
#     feature_type="tile",
#     method_configs=method_configs,
#      window_width=2, # 4
#      global_value=5 # 5
# )

#     plot_chain_results(
#     chain_results_tuned,
#     chain_true,
#     title="20-state chain - Zero Values",
#     out_dir="Chain+ZeroVal",
#     show=False,
# )

#     summary_rows = summarize_sweep_results(
#     chain_results_tuned,
#     out_dir="Chain+ZeroVal",
#     filename="summary.csv",
# )
#################################################################################

#     method_configs = make_method_configs(
#     vanilla_alphas=(0.01,0.01),
#     gated_alphas=(0.01,0.01),
#     gated_eta_maxs = (0.99 ,0.99),
#     #gated_lams=(0.0001,0.1,1, 5.0, 10 , 20, 30.0 , 60 , 90 , 100),
#     tdnots_alphas=(0.01,0.01),
#     tdnots_etas=(0.5 ,0.5),
# )

#     circular_results, circular_true, circular_X, circular_init_info = run_circular_mdp(
#         num_states=20,
#         num_episodes=500,
#         gamma=0.99,
#         init_mode="random_values",
#         init_scale=1.0,
#         seed=0,
#         window_width=8,
#         normalize_features=False,
#         reward_start=19,
#         reward_width=20,
#         reward_value=0.0, ### 1.0 for zero initialization
#         method_configs=method_configs,
#         init_pattern=None,
#     )

#     plot_chain_results(
#         circular_results,
#         circular_true,
#         title="20-state circular MDP local reward region",
#         out_dir="CircularMDP_target_shift_plots",
#         show=False,
#     )

#     summary_rows = summarize_sweep_results(
#         circular_results,
#         out_dir="CircularMDP_target_shift_plots",
#         filename="summary.csv",
#     )
###############################################################################################################
    method_configs = make_method_configs(
        vanilla_alphas=(0.05,),
        ssc_alphas=(0.05,),
        ssc_etas=(0.9,),
        adaptive_ssc_alphas=(0.05,),
        adaptive_eta_maxs=(0.9,),
        adaptive_ps=(0.1,),
        adaptive_taus=(0.01,),
    )
    results_by_pattern = {}

    for pattern in ["aligned", "alternating", "changing"]:

        circular_results, circular_true, circular_X, circular_init_info = run_circular_mdp(
            num_states=20,
            num_episodes=200,
            gamma=0.9,
            init_mode="paper_pattern",
            init_pattern=pattern,
            init_scale=1.0,
            seed=0,

            # Section 6.2 feature map:
            # each state has 3 consecutive active features
            window_width=3,
            normalize_features=False,

            # zero-reward circular MDP
            reward_start=0,
            reward_width=20,
            reward_value=0.0,

            method_configs=method_configs,
        )

        # plot_section_6_2_results(
        #     circular_results,
        #     title=f"20-state circular MDP {pattern} initialization",
        #     out_dir=f"Section6_2_circular_{pattern}",
        #     show=False,
        # )


        results_by_pattern[pattern] = circular_results
        summary_rows = summarize_sweep_results(
            circular_results,
            out_dir=f"Section6_2_circular_{pattern}",
            filename="summary.csv",
        )

    plot_section_6_2_grid(
        results_by_pattern=results_by_pattern,
        out_dir="Section6_2_circular_results",
        filename="section_6_2_circular_clean_bigfont",
        max_episode=500,
        xtick_step=50,
        show=False,
        )

    save_section_6_2_individual_panels(
    results_by_pattern=results_by_pattern,
    out_dir="Section6_2_circular_results",
    max_episode=500,
    xtick_step=50,
    include_legend=True,
    show=False,
    )