"""Task 4: which IPOPT starts find the best local optimum? Wide sweep, results go to JOURNAL.md.

Weak pendulum (1 kg, 1 m, 4 N.m, no friction), torques in blocks of 3 frames, arrival box.
Run: .venv/bin/python scripts/optimum_starts.py
"""
from least_action_wm.optimum.casadi_pendulum import solve

WIDE = [(hw, sg) for hw in range(1, 17) for sg in (1.0, -1.0)]

for n in (29, 30, 33, 42, 51, 81):
    found = {}
    for hw, sg in WIDE:
        r = solve(n, hw, sg)
        if r is not None:
            found.setdefault(round(r.effort, 3), []).append(f"{hw}{'+' if sg > 0 else '-'}")
    if not found:
        print(f"N={n}: no solution from {len(WIDE)} starts")
        continue
    print(f"N={n}: {sum(map(len, found.values()))}/{len(WIDE)} converged; effort <- starts:")
    for e in sorted(found):
        print(f"    {e:8.3f} <- {' '.join(found[e])}")
