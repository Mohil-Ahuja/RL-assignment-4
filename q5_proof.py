# Q5: Policy Improvement Theorem — ε-greedy Proof
#
# STATEMENT:
#   Prove that the ε-greedy policy π' derived from q_π,
#   where π is any ε-soft policy, satisfies:
#       v_{π'}(s) ≥ v_π(s)   for all s ∈ S
#
# ──────────────────────────────────────────────────────────
# PROOF
# ──────────────────────────────────────────────────────────
#
# Let π be any ε-soft policy, so π(a|s) ≥ ε/|A| for all s, a.
# Let π' be the ε-greedy policy w.r.t. q_π:
#
#   π'(a|s) = { 1 - ε + ε/|A|   if a = a* = argmax_a q_π(s,a)
#             { ε/|A|            otherwise
#
# We want to show:  Σ_a π'(a|s) · q_π(s,a) ≥ v_π(s)
#
# By the Policy Improvement Theorem, this implies v_{π'}(s) ≥ v_π(s).
#
# STEP 1: Express v_π(s) using the current policy π.
#
#   v_π(s) = Σ_a π(a|s) · q_π(s,a)
#
# STEP 2: Decompose π(a|s).
#
#   Since π is ε-soft: π(a|s) ≥ ε/|A| for all a.
#   Write  π(a|s) = ε/|A| + d(a|s),  where d(a|s) ≥ 0.
#   Since Σ_a π(a|s) = 1  and  Σ_a (ε/|A|) = ε,
#   we get  Σ_a d(a|s) = 1 - ε.
#
# STEP 3: Substitute into v_π(s).
#
#   v_π(s) = Σ_a [ε/|A| + d(a|s)] · q_π(s,a)
#          = (ε/|A|) Σ_a q_π(s,a)  +  Σ_a d(a|s) · q_π(s,a)
#
# STEP 4: Bound the second term.
#
#   Since d(a|s) ≥ 0 and Σ_a d(a|s) = 1 - ε:
#
#     Σ_a d(a|s) · q_π(s,a) ≤ (1 - ε) · max_a q_π(s,a)
#                             = (1 - ε) · q_π(s, a*)
#
#   (A weighted average is ≤ the maximum value, with non-negative weights summing to 1-ε.)
#
# STEP 5: Compute the ε-greedy side.
#
#   Σ_a π'(a|s) · q_π(s,a)
#       = (ε/|A|) Σ_{a≠a*} q_π(s,a)  +  [1 - ε + ε/|A|] · q_π(s,a*)
#       = (ε/|A|) Σ_a q_π(s,a)  +  (1 - ε) · q_π(s,a*)
#
# STEP 6: Compare.
#
#   From Step 3:
#       v_π(s) = (ε/|A|) Σ_a q_π(s,a)  +  Σ_a d(a|s) · q_π(s,a)
#
#   From Step 5:
#       Σ_a π'(a|s) · q_π(s,a) = (ε/|A|) Σ_a q_π(s,a)  +  (1-ε) · q_π(s,a*)
#
#   The first terms are identical. For the second terms, from Step 4:
#       Σ_a d(a|s) · q_π(s,a)  ≤  (1-ε) · q_π(s,a*)
#
#   Therefore:
#       Σ_a π'(a|s) · q_π(s,a) ≥ v_π(s)
#
# STEP 7: Apply the Policy Improvement Theorem.
#
#   Since Σ_a π'(a|s) · q_π(s,a) ≥ v_π(s) for all s ∈ S,
#   by the Policy Improvement Theorem:
#
#       v_{π'}(s) ≥ v_π(s)    for all s ∈ S          ∎
#
# ──────────────────────────────────────────────────────────

print("=" * 60)
print("Q5: Policy Improvement Theorem (ε-greedy)")
print("=" * 60)
print()
print("STATEMENT:")
print("  Prove: v_{π'}(s) ≥ v_π(s) for all s ∈ S,")
print("  where π' is ε-greedy w.r.t. q_π and π is any ε-soft policy.")
print()
print("PROOF SUMMARY:")
print("  1. v_π(s) = Σ_a π(a|s) q_π(s,a)")
print("  2. Decompose π(a|s) = ε/|A| + d(a|s), d(a|s)≥0, Σ d(a|s)=1-ε")
print("  3. v_π(s) = (ε/|A|) Σ_a q_π(s,a) + Σ_a d(a|s) q_π(s,a)")
print("  4. Σ_a d(a|s) q_π(s,a) ≤ (1-ε) max_a q_π(s,a)")
print("  5. Σ_a π'(a|s) q_π(s,a) = (ε/|A|) Σ_a q_π(s,a) + (1-ε) q_π(s,a*)")
print("  6. Combining: Σ_a π'(a|s) q_π(s,a) ≥ v_π(s)")
print("  7. By Policy Improvement Theorem: v_{π'}(s) ≥ v_π(s)  ∎")
print()
print("(See full proof in comments of this file.)")
