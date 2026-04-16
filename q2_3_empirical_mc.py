"""
Q2.3: Empirical MC from Trajectories
Hand-calculation style — compute V(s), Q(s,a), P(s'|s,a), R(s,a), π(a|s)
from three given episodes in an undiscounted MDP (γ=1).
"""
import numpy as np

# ──────────────────────────────────────────────
# Given episodes  (state, action, reward)
# ──────────────────────────────────────────────
episodes = [
    [("s1","a1",3), ("s1","a2",2), ("s2","a2",-4), ("s1","a2",4), ("s2","a1",-3)],
    [("s2","a1",-2), ("s1","a2",3), ("s2","a2",-3)],
    [("s1","a1",1), ("s1","a2",4), ("s1","a2",1), ("s2","a1",-1)],
]

states  = ["s1", "s2"]
actions = ["a1", "a2"]
gamma   = 1.0

print("=" * 60)
print("Q2.3: Empirical MC from Trajectories")
print("=" * 60)

# ──────────────────────────────────────────────
# Helper: compute returns for an episode
# ──────────────────────────────────────────────
def compute_returns(episode, gamma=1.0):
    T = len(episode)
    G = [0.0] * T
    G[T - 1] = episode[T - 1][2]
    for t in range(T - 2, -1, -1):
        G[t] = episode[t][2] + gamma * G[t + 1]
    return G


# ══════════════════════════════════════════════
# (a) First-visit V(s)
# ══════════════════════════════════════════════
print("\n(a) First-visit V(s)")
print("-" * 40)
fv_returns = {s: [] for s in states}

for ep_idx, ep in enumerate(episodes):
    G = compute_returns(ep, gamma)
    visited = set()
    for t, (s, a, r) in enumerate(ep):
        if s not in visited:
            visited.add(s)
            fv_returns[s].append(G[t])
            print(f"  Episode {ep_idx+1}: first visit to {s} at t={t}, G={G[t]:.1f}")

print()
for s in states:
    vals = fv_returns[s]
    mean = np.mean(vals)
    print(f"  V({s}) = mean({vals}) = {mean:.4f}")


# ══════════════════════════════════════════════
# (b) Every-visit V(s)
# ══════════════════════════════════════════════
print("\n(b) Every-visit V(s)")
print("-" * 40)
ev_returns = {s: [] for s in states}

for ep_idx, ep in enumerate(episodes):
    G = compute_returns(ep, gamma)
    for t, (s, a, r) in enumerate(ep):
        ev_returns[s].append(G[t])

for s in states:
    vals = ev_returns[s]
    mean = np.mean(vals)
    print(f"  V({s}) = mean({vals}) = {mean:.4f}")


# ══════════════════════════════════════════════
# (c) First-visit Q(s, a)
# ══════════════════════════════════════════════
print("\n(c) First-visit Q(s, a)")
print("-" * 40)
fv_q_returns = {(s, a): [] for s in states for a in actions}

for ep_idx, ep in enumerate(episodes):
    G = compute_returns(ep, gamma)
    visited = set()
    for t, (s, a, r) in enumerate(ep):
        if (s, a) not in visited:
            visited.add((s, a))
            fv_q_returns[(s, a)].append(G[t])

print(f"  {'(s,a)':<12} {'Returns':<30} {'Q(s,a)':<10}")
for s in states:
    for a in actions:
        key = (s, a)
        vals = fv_q_returns[key]
        mean = np.mean(vals) if vals else 0.0
        print(f"  ({s},{a})    {str(vals):<30} {mean:.4f}")


# ══════════════════════════════════════════════
# (d) Estimate P(s'|s,a) and R(s,a)
# ══════════════════════════════════════════════
print("\n(d) Transition probabilities P(s'|s,a) and expected reward R(s,a)")
print("-" * 40)

# Extract transitions: (s, a) → (s', r)
transitions = {(s, a): [] for s in states for a in actions}

for ep in episodes:
    for t in range(len(ep)):
        s, a, r = ep[t]
        if t + 1 < len(ep):
            s_next = ep[t + 1][0]
        else:
            s_next = "terminal"
        transitions[(s, a)].append((s_next, r))

print(f"\n  {'(s,a)':<12} {'P(s1|s,a)':<12} {'P(s2|s,a)':<12} {'P(term|s,a)':<14} {'R(s,a)':<10}")
for s in states:
    for a in actions:
        trans = transitions[(s, a)]
        n = len(trans)
        next_states = [t[0] for t in trans]
        rewards = [t[1] for t in trans]
        p_s1 = next_states.count("s1") / n
        p_s2 = next_states.count("s2") / n
        p_term = next_states.count("terminal") / n
        r_avg = np.mean(rewards)
        print(f"  ({s},{a})    {p_s1:<12.3f} {p_s2:<12.3f} {p_term:<14.3f} {r_avg:<10.4f}")


# ══════════════════════════════════════════════
# (e) Estimate π(a|s) — behavioral policy
# ══════════════════════════════════════════════
print("\n(e) Estimated behavioral policy π(a|s)")
print("-" * 40)

action_counts = {(s, a): 0 for s in states for a in actions}
state_counts = {s: 0 for s in states}

for ep in episodes:
    for s, a, r in ep:
        action_counts[(s, a)] += 1
        state_counts[s] += 1

print(f"  {'State':<8} {'π(a1|s)':<12} {'π(a2|s)':<12}")
for s in states:
    total = state_counts[s]
    p_a1 = action_counts[(s, "a1")] / total
    p_a2 = action_counts[(s, "a2")] / total
    print(f"  {s:<8} {p_a1:<12.4f} {p_a2:<12.4f}")

print("\nDone with Q2.3!")
