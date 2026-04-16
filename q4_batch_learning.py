"""
Part 4: Batch Learning
Q4.1 - Batch TD(0)
Q4.2 - Comparison (Batch TD vs Monte Carlo)
"""
import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs("plots", exist_ok=True)

# ──────────────────────────────────────────────
# Dataset (8 episodes, γ = 1)
# ──────────────────────────────────────────────
# Each episode: list of (state, reward, next_state)
# "T" = terminal (absorbing state)
dataset_episodes = [
    [("A", 0, "B"), ("B", 0, "T")],   # Episode 1
    [("B", 1, "T")],                    # Episode 2
    [("B", 1, "T")],                    # Episode 3
    [("B", 1, "T")],                    # Episode 4
    [("B", 1, "T")],                    # Episode 5
    [("B", 1, "T")],                    # Episode 6
    [("B", 1, "T")],                    # Episode 7
    [("B", 0, "T")],                    # Episode 8
]

# Flatten into transitions list
all_transitions = []
for ep in dataset_episodes:
    for (s, r, s_next) in ep:
        all_transitions.append((s, r, s_next))

states = ["A", "B"]
gamma = 1.0

# ══════════════════════════════════════════════
# Q4.1 — Batch TD(0)
# ══════════════════════════════════════════════
print("=" * 60)
print("Q4.1: Batch TD(0)")
print("=" * 60)

print("\nDataset:")
for i, ep in enumerate(dataset_episodes, 1):
    parts = []
    for s, r, sn in ep:
        parts.append(f"{s}→(r={r})→{sn}")
    print(f"  Episode {i}: {', '.join(parts)}")

print(f"\nTotal transitions: {len(all_transitions)}")

def batch_td0(transitions, states, gamma=1.0, alpha=0.01, theta=1e-6, max_iter=50000):
    """
    Batch TD(0): repeatedly sweep through all transitions until convergence.
    """
    V = {s: 0.0 for s in states}
    V["T"] = 0.0   # terminal value
    deltas = []

    for iteration in range(max_iter):
        V_old = {s: V[s] for s in states}
        for s, r, s_next in transitions:
            td_target = r + gamma * V.get(s_next, 0.0)
            V[s] += alpha * (td_target - V[s])

        delta = max(abs(V[s] - V_old[s]) for s in states)
        deltas.append(delta)
        if delta < theta:
            break

    return V, deltas

V_td, deltas_td = batch_td0(all_transitions, states, gamma=1.0, alpha=0.01, theta=1e-8)

print(f"\nBatch TD(0) results (converged in {len(deltas_td)} iterations):")
for s in states:
    print(f"  V({s}) = {V_td[s]:.6f}")

# Convergence plot
plt.figure(figsize=(10, 5))
plt.plot(range(1, len(deltas_td) + 1), deltas_td, linewidth=1.5, color="steelblue")
plt.xlabel("Iteration (full sweep)")
plt.ylabel(r"$\max_s |V_{k+1}(s) - V_k(s)|$")
plt.title("Q4.1 — Batch TD(0) Convergence")
plt.yscale("log")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("plots/q4_1_batch_td0_convergence.png", dpi=150)
plt.close()
print("[Saved] plots/q4_1_batch_td0_convergence.png")


# ══════════════════════════════════════════════
# Q4.2 — Comparison: Batch TD vs Monte Carlo
# ══════════════════════════════════════════════
print("\n" + "=" * 60)
print("Q4.2: Comparison — Batch TD vs Monte Carlo")
print("=" * 60)

# Batch MC: average return from each state across all episodes that visit it
def batch_mc(episodes, states, gamma=1.0):
    """Compute MC value estimates from batch of episodes."""
    returns = {s: [] for s in states}

    for ep in episodes:
        # compute return from each step to end
        G = 0.0
        step_returns = []
        for i in range(len(ep) - 1, -1, -1):
            s, r, s_next = ep[i]
            G = r + gamma * G
            step_returns.append((s, G))
        step_returns.reverse()

        # First-visit: only count first occurrence per episode
        visited = set()
        for s, g in step_returns:
            if s not in visited:
                visited.add(s)
                returns[s].append(g)

    V = {}
    for s in states:
        V[s] = np.mean(returns[s]) if returns[s] else 0.0
    return V

V_mc = batch_mc(dataset_episodes, states, gamma=1.0)

print(f"\n{'Method':<15} {'V(A)':<12} {'V(B)':<12}")
print("-" * 39)
print(f"{'Batch TD(0)':<15} {V_td['A']:<12.4f} {V_td['B']:<12.4f}")
print(f"{'Batch MC':<15} {V_mc['A']:<12.4f} {V_mc['B']:<12.4f}")

print("\n--- Analysis ---")
print("• V(B): Both methods agree → V(B) = 6/8 = 0.75")
print("  (6 out of 8 episodes from B yield reward 1, 2 yield reward 0)")
print()
print("• V(A): Key difference!")
print("  - Batch MC:  V(A) = 0.0  (only 1 episode visits A, total return = 0+0 = 0)")
print("  - Batch TD:  V(A) = 0.75 (bootstraps: V(A) = r + γ·V(B) = 0 + 0.75 = 0.75)")
print()
print("  TD exploits the Markov property — it uses the estimated V(B) to update V(A),")
print("  yielding the certainty-equivalence MLE estimate. MC only uses actual complete")
print("  returns, so with a single episode from A it cannot generalize.")

# Comparative bar chart
fig, ax = plt.subplots(figsize=(7, 5))
x = np.arange(len(states))
width = 0.3
ax.bar(x - width/2, [V_td[s] for s in states], width, label="Batch TD(0)", color="steelblue")
ax.bar(x + width/2, [V_mc[s] for s in states], width, label="Batch MC", color="salmon")
ax.set_xticks(x)
ax.set_xticklabels(states)
ax.set_ylabel("V(s)")
ax.set_title("Q4.2 — Batch TD(0) vs Monte Carlo")
ax.legend()
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("plots/q4_2_comparison.png", dpi=150)
plt.close()
print("\n[Saved] plots/q4_2_comparison.png")

print("\nDone with Part 4!")
