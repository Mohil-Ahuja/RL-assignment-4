"""
Part 2: Monte Carlo Prediction
Q2.1 - MC Prediction (2×3 grid, always-UP)
Q2.2 - Convergence Analysis (First-visit vs Every-visit)
"""
import numpy as np
import matplotlib.pyplot as plt
import os
from gridworld import GridWorld

os.makedirs("plots", exist_ok=True)
np.random.seed(42)

# ──────────────────────────────────────────────
# MC algorithms
# ──────────────────────────────────────────────

def first_visit_mc(env, gamma=1.0, num_episodes=5000):
    """First-visit Monte Carlo prediction. Returns V and per-episode V history."""
    V = np.zeros(env.n_states)
    returns_sum = np.zeros(env.n_states)
    returns_count = np.zeros(env.n_states)
    V_history = []

    for _ in range(num_episodes):
        episode = env.generate_episode()
        G = 0.0
        first_visit = {}
        for t, (s, a, r) in enumerate(episode):
            if s not in first_visit:
                first_visit[s] = t

        for t in range(len(episode) - 1, -1, -1):
            s, a, r = episode[t]
            G = gamma * G + r
            if first_visit[s] == t:
                returns_sum[s] += G
                returns_count[s] += 1
                V[s] = returns_sum[s] / returns_count[s]

        V_history.append(V.copy())
    return V, V_history


def every_visit_mc(env, gamma=1.0, num_episodes=5000):
    """Every-visit Monte Carlo prediction. Returns V and per-episode V history."""
    V = np.zeros(env.n_states)
    returns_sum = np.zeros(env.n_states)
    returns_count = np.zeros(env.n_states)
    V_history = []

    for _ in range(num_episodes):
        episode = env.generate_episode()
        G = 0.0
        for t in range(len(episode) - 1, -1, -1):
            s, a, r = episode[t]
            G = gamma * G + r
            returns_sum[s] += G
            returns_count[s] += 1
            V[s] = returns_sum[s] / returns_count[s]

        V_history.append(V.copy())
    return V, V_history


# ══════════════════════════════════════════════
# Q2.1 — MC Prediction on 2×3 grid
# ══════════════════════════════════════════════
print("=" * 60)
print("Q2.1: MC Prediction (2×3 grid, always-UP policy)")
print("=" * 60)

# Custom reward: reward on entry to terminal states
def reward_fn(state, action, next_state):
    if next_state == 0:   return -1.0   # S0: top-left
    if next_state == 1:   return  1.0   # S1: top-middle
    if next_state == 2:   return  0.0   # S2: top-right
    return 0.0

env_mc = GridWorld(N=2, terminal_states={0, 1, 2}, ncols=3, reward_fn=reward_fn)

# Set always-UP policy
up_policy = np.zeros((env_mc.n_states, env_mc.n_actions))
up_policy[:, 0] = 1.0   # action 0 = up
env_mc.set_policy(up_policy)

print("\nTrue values: V(S3)=-1, V(S4)=+1, V(S5)=0, V(S0)=V(S1)=V(S2)=0")

NUM_EPISODES = 3000

V_fv, hist_fv = first_visit_mc(env_mc, gamma=1.0, num_episodes=NUM_EPISODES)
V_ev, hist_ev = every_visit_mc(env_mc, gamma=1.0, num_episodes=NUM_EPISODES)

print(f"\nFirst-visit MC  (after {NUM_EPISODES} episodes):")
print(f"  V(S0)={V_fv[0]:.4f}  V(S1)={V_fv[1]:.4f}  V(S2)={V_fv[2]:.4f}")
print(f"  V(S3)={V_fv[3]:.4f}  V(S4)={V_fv[4]:.4f}  V(S5)={V_fv[5]:.4f}")

print(f"\nEvery-visit MC  (after {NUM_EPISODES} episodes):")
print(f"  V(S0)={V_ev[0]:.4f}  V(S1)={V_ev[1]:.4f}  V(S2)={V_ev[2]:.4f}")
print(f"  V(S3)={V_ev[3]:.4f}  V(S4)={V_ev[4]:.4f}  V(S5)={V_ev[5]:.4f}")

# Learning curves — V(s) for each non-terminal state over episodes
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
state_labels = {3: "S3 (true=-1)", 4: "S4 (true=+1)", 5: "S5 (true=0)"}
true_vals = {3: -1.0, 4: 1.0, 5: 0.0}

for idx, s in enumerate([3, 4, 5]):
    ax = axes[idx]
    fv_vals = [h[s] for h in hist_fv]
    ev_vals = [h[s] for h in hist_ev]
    ax.plot(fv_vals, label="First-visit MC", alpha=0.8)
    ax.plot(ev_vals, label="Every-visit MC", alpha=0.8)
    ax.axhline(true_vals[s], color="k", linestyle="--", label="True value")
    ax.set_xlabel("Episodes")
    ax.set_ylabel("V(s)")
    ax.set_title(state_labels[s])
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

plt.suptitle("Q2.1 — MC Value Estimates Over Episodes", fontsize=13)
plt.tight_layout()
plt.savefig("plots/q2_1_learning_curves.png", dpi=150)
plt.close()
print("\n[Saved] plots/q2_1_learning_curves.png")


# ══════════════════════════════════════════════
# Q2.2 — Convergence Analysis
# ══════════════════════════════════════════════
print("\n" + "=" * 60)
print("Q2.2: Convergence Analysis")
print("=" * 60)

CONV_THRESHOLD = 0.01

def compute_max_change(V_history, n_states):
    """Compute max |V_{k+1}(s) - V_k(s)| for each episode."""
    changes = []
    for k in range(1, len(V_history)):
        delta = max(abs(V_history[k][s] - V_history[k - 1][s]) for s in range(n_states))
        changes.append(delta)
    return changes

changes_fv = compute_max_change(hist_fv, env_mc.n_states)
changes_ev = compute_max_change(hist_ev, env_mc.n_states)

# Find convergence episode
def find_convergence(changes, threshold):
    for i, c in enumerate(changes):
        if c < threshold:
            return i + 2  # +2 because changes[0] is between episode 1 and 2
    return len(changes)

conv_fv = find_convergence(changes_fv, CONV_THRESHOLD)
conv_ev = find_convergence(changes_ev, CONV_THRESHOLD)
print(f"\nFirst-visit MC converged at episode ≈ {conv_fv}")
print(f"Every-visit MC converged at episode ≈ {conv_ev}")

plt.figure(figsize=(10, 5))
plt.plot(range(2, len(changes_fv) + 2), changes_fv, label="First-visit MC", alpha=0.7)
plt.plot(range(2, len(changes_ev) + 2), changes_ev, label="Every-visit MC", alpha=0.7)
plt.axhline(CONV_THRESHOLD, color="r", linestyle="--", label=f"θ = {CONV_THRESHOLD}")
plt.xlabel("Episode")
plt.ylabel(r"$\max_s |V_{k+1}(s) - V_k(s)|$")
plt.title("Q2.2 — Convergence: First-visit vs Every-visit MC")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("plots/q2_2_convergence.png", dpi=150)
plt.close()
print("[Saved] plots/q2_2_convergence.png")

print("\nDone with Part 2 (Q2.1 & Q2.2)!")
