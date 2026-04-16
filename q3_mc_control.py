"""
Part 3: Monte Carlo Control
Q3.1 - First-Visit MC Control (single trajectory)
Q3.2 - Policy Identification (ε = 0.23)
"""
import numpy as np

# ══════════════════════════════════════════════
# Q3.1 — First-Visit MC Control
# ══════════════════════════════════════════════
print("=" * 60)
print("Q3.1: First-Visit MC Control")
print("=" * 60)

# Given trajectory (γ = 1, undiscounted)
# States: A, B   Actions: a1, a2
trajectory = [("A","a1",2), ("A","a2",-1), ("B","a2",3), ("A","a2",2), ("A","a1",-1), ("B","a1",-4)]

states  = ["A", "B"]
actions = ["a1", "a2"]

# Step 1: Compute returns G_t
T = len(trajectory)
G = [0.0] * T
G[T - 1] = trajectory[T - 1][2]
for t in range(T - 2, -1, -1):
    G[t] = trajectory[t][2] + G[t + 1]

print("\nStep 1 — Returns G_t:")
print(f"  {'t':<4} {'(s, a, r)':<16} {'G_t':<8}")
print("  " + "-" * 28)
for t in range(T):
    s, a, r = trajectory[t]
    print(f"  {t:<4} ({s}, {a}, {r:+d})       {G[t]:+.1f}")

# Step 2: First-visit Q(s, a)
print("\nStep 2 — First-visit Q(s, a):")
Q_returns = {(s, a): [] for s in states for a in actions}
visited = set()
for t in range(T):
    s, a, r = trajectory[t]
    if (s, a) not in visited:
        visited.add((s, a))
        Q_returns[(s, a)].append(G[t])

print(f"\n  {'(s,a)':<10} {'First-visit G':<18} {'Q(s,a)':<10}")
print("  " + "-" * 38)
Q = {}
for s in states:
    for a in actions:
        key = (s, a)
        vals = Q_returns[key]
        q_val = np.mean(vals) if vals else 0.0
        Q[key] = q_val
        print(f"  ({s},{a})     {str(vals):<18} {q_val:+.4f}")

# Step 3: Greedy policy
print("\nStep 3 — Greedy policy:")
for s in states:
    q_a1 = Q[(s, "a1")]
    q_a2 = Q[(s, "a2")]
    best = "a1" if q_a1 >= q_a2 else "a2"
    print(f"  State {s}: Q({s},a1)={q_a1:+.1f}, Q({s},a2)={q_a2:+.1f} → π*({s}) = {best}")

# Table of returns
print("\n--- Table of Returns ---")
print(f"  {'t':<4} {'State':<8} {'Action':<8} {'Reward':<8} {'G_t':<8}")
for t in range(T):
    s, a, r = trajectory[t]
    print(f"  {t:<4} {s:<8} {a:<8} {r:<+8} {G[t]:<+8.1f}")


# ══════════════════════════════════════════════
# Q3.2 — Policy Identification (ε = 0.23)
# ══════════════════════════════════════════════
print("\n" + "=" * 60)
print("Q3.2: Policy Identification (ε = 0.23)")
print("=" * 60)

epsilon = 0.23
n_actions = 2

greedy_prob = 1 - epsilon + epsilon / n_actions
non_greedy_prob = epsilon / n_actions

print(f"\nε = {epsilon}, |A| = {n_actions}")
print(f"Greedy action probability:     1 - ε + ε/|A| = {greedy_prob:.3f}")
print(f"Non-greedy action probability: ε/|A|          = {non_greedy_prob:.3f}")

print("\nFrom Q3.1, greedy actions:")
print("  State A: π*(A) = a1  (Q(A,a1)=+1.0 > Q(A,a2)=-1.0)")
print("  State B: π*(B) = a2  (Q(B,a2)= 0.0 > Q(B,a1)=-4.0)")

print("\nε-greedy policy:")
print(f"  A: π(a1|A) = {greedy_prob:.3f},  π(a2|A) = {non_greedy_prob:.3f}")
print(f"  B: π(a1|B) = {non_greedy_prob:.3f},  π(a2|B) = {greedy_prob:.3f}")

print("\nOption analysis:")
options = {
    1: {"A": (0.885, 0.115), "B": (0.115, 0.885)},
    2: {"A": (0.885, 0.115), "B": (0.885, 0.115)},
    3: {"A": (0.77, 0.23),   "B": (0.115, 0.885)},
    4: {"A": (0.115, 0.885), "B": (0.885, 0.115)},
}
for opt, pol in options.items():
    match = (abs(pol["A"][0] - greedy_prob) < 0.01 and
             abs(pol["B"][1] - greedy_prob) < 0.01)
    tag = " ✓ CORRECT" if match else ""
    print(f"  Option ({opt}): A=({pol['A'][0]},{pol['A'][1]}), B=({pol['B'][0]},{pol['B'][1]}){tag}")

print("\n>>> Answer: Option (1)")
print("    Justification: From Q3.1, greedy action for A is a1 (Q=+1 > Q=-1)")
print("    and greedy action for B is a2 (Q=0 > Q=-4). Under ε-greedy with")
print("    ε=0.23, greedy gets 0.885 and non-greedy gets 0.115. Option (1) matches.")

print("\nDone with Part 3!")
