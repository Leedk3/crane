"""
Analyze cooperative planning experiment results.

Metrics:
  SR         = success rate (primary capability metric)
  plan_len   = avg plan length on successful problems (conditional efficiency)
  exp_energy = SR * avg_plan_len (expected energy; 0 for failures)

Note on plan_len: Conditional averages have survivorship bias — methods that fail
on hard/long problems appear shorter. Use exp_energy or compare plan_len only
within the same SR group.

Usage:
    python scripts/analyze_cooperative_results.py
"""

# ── 10×10 Medium (n=20, timeout=60s) ─────────────────────────────────────────
RESULTS_10x10 = [
    # (method_name, sr, avg_time, plan_len, n_fail, fail_set)
    ("Pure FD",          1.000, 1.64,  33.45, 0,  set()),
    ("PLOI",             0.500, 2.94,  43.30, 10, set()),  # 10 unnamed timeouts
    ("Flax+manual",      1.000, 6.18,  38.45, 0,  set()),
    ("LLM-Flax+manual",  1.000, 8.37,  36.85, 0,  set()),
    ("LLM-Flax+multi",   1.000, 9.67,  35.80, 0,  set()),
    ("CRANE(old)",       1.000, 11.08, 35.65, 0,  set()),
    ("CRANE(fixed)",     1.000, 13.56, 33.80, 0,  set()),
]

# ── 12×12 Hard (n=12, timeout=120s) ──────────────────────────────────────────
RESULTS_12x12 = [
    # (method_name, sr, avg_time, plan_len, n_fail, fail_set)
    ("Pure FD",          1.000, 13.97, 50.50, 0,  set()),
    ("PLOI",             0.250, 43.13, 32.00, 9,  {"p4","p11","p7","p10","p6","p8","p0","p1","p2"}),
    ("Flax+manual",      1.000, 30.51, 53.83, 0,  set()),
    ("LLM-Flax+manual",  0.917, 21.77, 43.73, 1,  {"p8"}),
    ("LLM-Flax+multi",   0.917, 35.52, 52.91, 1,  {"p1"}),
    # Ablation: CRANE components in isolation
    ("CRANE-no-lock",    0.833, 24.63, 60.50, 2,  {"p7","p8"}),  # robot-pin only
    ("CRANE-no-pin",     0.833, 28.29, 52.50, 2,  {"p7","p8"}),  # EH-lock only
    ("CRANE(old)",       0.833, 33.90, 50.60, 2,  {"p8","p10"}),
    ("CRANE(fixed)",     0.917, 26.72, 47.64, 1,  {"p8"}),       # full CRANE
]


def print_table(rows, title, n_total):
    """Print results table with both conditional plan_len and expected energy."""
    print(f"\n{'='*78}")
    print(f"  {title}")
    print(f"{'='*78}")
    print(f"{'Method':<20} {'SR':>6} {'Time':>7} {'PlanLen*':>9} {'ExpEnergy†':>11} {'Failures'}")
    print(f"  {'* conditional on success (survivorship bias if SR differs)':}")
    print(f"  {'† SR × PlanLen (fair cross-SR comparison)':}")
    print(f"{'-'*78}")

    for name, sr, time, plan_len, n_fail, fails in rows:
        exp_energy = sr * plan_len
        fail_str = ", ".join(sorted(fails)) if fails else "—"
        print(f"{name:<20} {sr:>6.3f} {time:>7.2f} {plan_len:>9.2f} {exp_energy:>11.2f}  {fail_str}")

    print()
    # Expected energy ranking
    sorted_by_ee = sorted(rows, key=lambda r: r[0] != "Pure FD" and -r[1] * r[3])
    print(f"  Expected energy ranking (lower = better efficiency + coverage):")
    for rank, (name, sr, _, plan_len, _, _) in enumerate(
            sorted(rows, key=lambda r: r[1]*r[3], reverse=True), 1):
        print(f"    {rank}. {name}: SR={sr:.3f} × PlanLen={plan_len:.1f} = {sr*plan_len:.2f}")


def ablation_summary():
    """Print the ablation table for CRANE components."""
    print(f"\n{'='*78}")
    print("  CRANE Ablation (12×12 Hard)")
    print(f"{'='*78}")
    print(f"  What each variant has:")
    print(f"  {'Variant':<20} {'Robot Pinning':>15} {'EH Lock':>9} {'SR':>6} {'PlanLen':>8}")
    print(f"  {'-'*60}")

    ablation = [
        ("LLM-Flax+multi",  False, False, 0.917, 52.91),
        ("CRANE-no-lock",   True,  False, 0.833, 60.50),
        ("CRANE-no-pin",    False, True,  0.833, 52.50),
        ("CRANE(fixed)",    True,  True,  0.917, 47.64),
    ]
    for name, pin, lock, sr, plan_len in ablation:
        pin_str = "YES" if pin else "no"
        lock_str = "YES" if lock else "no"
        print(f"  {name:<20} {pin_str:>15} {lock_str:>9} {sr:>6.3f} {plan_len:>8.2f}")

    print()
    print("  Key findings:")
    print("  - Robot pinning alone HURTS (larger initial set → Step1 harder)")
    print("  - EH lock alone: same SR as pinning, shorter plans (52.5 < 60.5)")
    print("  - Both together: synergistic — SR recovers to 0.917, plans shorten to 47.64")
    print("  - EH lock forces cooperative moves (no detour), pinning gives FD position context")


if __name__ == "__main__":
    print_table(RESULTS_10x10, "10×10 Medium  (n=20 test, timeout=60s)", n_total=20)
    print_table(RESULTS_12x12, "12×12 Hard    (n=12 test, timeout=120s)", n_total=12)
    ablation_summary()
