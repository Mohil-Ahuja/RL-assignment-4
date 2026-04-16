"""
Part 1: Policy Evaluation (Dynamic Programming)
Q1.1 - Iterative Policy Evaluation
Q1.2 - Parameter Sensitivity
Q1.3 - Stochastic Dynamics
"""
import numpy as np
import matplotlib.pyplot as plt
import os
from gridworld import GridWorld

os.makedirs("plots", exist_ok=True)

# ──────────────────────────────────────────────
# Core algorithm
# ──────────────────────────────────────────────
def iterative_policy_evaluation(env, gamma=1.0, theta=1e-6):
    """
    Iterative policy evaluation using the Bellman expectation equation.
    Returns V, number of iterations, and list of max-deltas per iteration.
    """
    V = np.zeros(env.n_states)
    deltas = []
    iterations = 0

    while True:
        delta = 0.0
        V_new = np.zeros(env.n_states)
        for s in range(env.n_states):
            if env.is_terminal(s):
                V_new[s] = 0.0
                continue
            v = 0.0
            for a in range(env.n_actions):
                for prob, ns, reward, done in env.get_transitions(s, a):
                    ns_val = V[ns] if ns < env.n_states else 0.0
                    v += env.policy[s][a] * prob * (reward + gamma * ns_val)
            V_new[s] = v
            delta = max(delta, abs(V_new[s] - V[s]))
        V = V_new
        deltas.append(delta)
        iterations += 1
        if delta < theta:
            break
    return V, iterations, deltas


# ══════════════════════════════════════════════
# Q1.1 — Iterative Policy Evaluation (4×4 grid)
# ══════════════════════════════════════════════
print("=" * 60)
print("Q1.1: Iterative Policy Evaluation")
print("=" * 60)

env_q11 = GridWorld(N=4, terminal_states={0, 15})
theta_q11 = 1e-6
V_q11, iters_q11, deltas_q11 = iterative_policy_evaluation(env_q11, gamma=1.0, theta=theta_q11)

print(f"\nGrid: 4×4 | γ = 1.0 | θ = {theta_q11}")
print(f"Converged in {iters_q11} iterations\n")
print("Final value function V(s):")
env_q11.render_values(V_q11, fmt=".2f")

# Convergence plot
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(deltas_q11) + 1), deltas_q11, linewidth=2)
plt.xlabel("Iteration")
plt.ylabel(r"$\max_s |V_{k+1}(s) - V_k(s)|$")
plt.title("Q1.1 — Convergence of Iterative Policy Evaluation (4×4)")
plt.yscale("log")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("plots/q1_1_convergence.png", dpi=150)
plt.close()
print("\n[Saved] plots/q1_1_convergence.png")


# ══════════════════════════════════════════════
# Q1.2 — Parameter Sensitivity
# ══════════════════════════════════════════════
print("\n" + "=" * 60)
print("Q1.2: Parameter Sensitivity")
print("=" * 60)

# --- Vary γ (N=4, θ=1e-6) ---
gammas = [1.0, 0.9, 0.5]
plt.figure(figsize=(10, 5))
for g in gammas:
    env_tmp = GridWorld(N=4, terminal_states={0, 15})
    V_tmp, it_tmp, d_tmp = iterative_policy_evaluation(env_tmp, gamma=g, theta=1e-6)
    plt.plot(range(1, len(d_tmp) + 1), d_tmp, label=f"γ={g}", linewidth=2)
    print(f"\nγ = {g} → {it_tmp} iterations")
    print(f"  V(s) grid:")
    env_tmp.render_values(V_tmp, fmt=".2f")
plt.xlabel("Iteration")
plt.ylabel(r"$\max_s |V_{k+1} - V_k|$")
plt.title("Q1.2 — Effect of Discount Factor γ on Convergence")
plt.yscale("log")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("plots/q1_2_gamma_convergence.png", dpi=150)
plt.close()
print("\n[Saved] plots/q1_2_gamma_convergence.png")

# --- Vary θ (N=4, γ=1) ---
thetas = [1e-2, 1e-6]
plt.figure(figsize=(10, 5))
for th in thetas:
    env_tmp = GridWorld(N=4, terminal_states={0, 15})
    V_tmp, it_tmp, d_tmp = iterative_policy_evaluation(env_tmp, gamma=1.0, theta=th)
    plt.plot(range(1, len(d_tmp) + 1), d_tmp, label=f"θ={th:.0e}", linewidth=2)
    print(f"\nθ = {th:.0e} → {it_tmp} iterations")
plt.xlabel("Iteration")
plt.ylabel(r"$\max_s |V_{k+1} - V_k|$")
plt.title("Q1.2 — Effect of Threshold θ on Convergence")
plt.yscale("log")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("plots/q1_2_theta_convergence.png", dpi=150)
plt.close()
print("[Saved] plots/q1_2_theta_convergence.png")

# --- Vary N (γ=1, θ=1e-6) ---
Ns = [4, 5, 10]
plt.figure(figsize=(10, 5))
for N in Ns:
    ts = {0, N * N - 1}
    env_tmp = GridWorld(N=N, terminal_states=ts)
    V_tmp, it_tmp, d_tmp = iterative_policy_evaluation(env_tmp, gamma=1.0, theta=1e-6)
    plt.plot(range(1, len(d_tmp) + 1), d_tmp, label=f"N={N}", linewidth=2)
    print(f"\nN = {N} → {it_tmp} iterations")
plt.xlabel("Iteration")
plt.ylabel(r"$\max_s |V_{k+1} - V_k|$")
plt.title("Q1.2 — Effect of Grid Size N on Convergence")
plt.yscale("log")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("plots/q1_2_N_convergence.png", dpi=150)
plt.close()
print("[Saved] plots/q1_2_N_convergence.png")

print("\n--- Analysis ---")
print("- Smaller gamma reduces value magnitudes and speeds convergence.")
print("- Larger grids require more iterations (values propagate further).")
print("- Tighter theta gives more accurate results but needs more iterations.")


# ══════════════════════════════════════════════
# Q1.3 — Stochastic Dynamics
# ══════════════════════════════════════════════
print("\n" + "=" * 60)
print("Q1.3: Stochastic Dynamics")
print("=" * 60)

env_det = GridWorld(N=4, terminal_states={0, 15}, stochastic=False)
env_sto = GridWorld(N=4, terminal_states={0, 15}, stochastic=True, slip_prob=0.1)

V_det, _, _ = iterative_policy_evaluation(env_det, gamma=1.0, theta=1e-6)
V_sto, _, _ = iterative_policy_evaluation(env_sto, gamma=1.0, theta=1e-6)

print("\nDeterministic V(s):")
env_det.render_values(V_det, fmt=".2f")
print("\nStochastic V(s) (slip=0.1):")
env_sto.render_values(V_sto, fmt=".2f")

diff = V_sto - V_det
print("\nDifference V_stochastic - V_deterministic:")
env_det.render_values(diff, fmt=".2f")

# Heatmap
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, data, title in zip(
    axes,
    [V_det.reshape(4, 4), V_sto.reshape(4, 4), diff.reshape(4, 4)],
    ["Deterministic V(s)", "Stochastic V(s)", "V_stoch − V_det"],
):
    im = ax.imshow(data, cmap="RdBu_r", aspect="equal")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{data[i, j]:.1f}", ha="center", va="center", fontsize=9)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
plt.suptitle("Q1.3 — Deterministic vs Stochastic Value Functions", fontsize=13)
plt.tight_layout()
plt.savefig("plots/q1_3_heatmap.png", dpi=150)
plt.close()
print("\n[Saved] plots/q1_3_heatmap.png")

print("\nDone with Part 1!")
