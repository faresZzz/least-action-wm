"""Table 2 de J0 en détail : graines du planificateur, intervalle par épisodes, accord épisode par épisode avec le papier.
Lit runs/j0_eval/planning (nous, graine de modèle 0) et les CSV bruts du papier (3 graines de modèle)."""
import csv, json, random, statistics as st, sys
from pathlib import Path
OURS = Path('runs/j0_eval/planning')
PAPER = Path('third_party/LeHami/paper_figures/data/actuated_pendulum/planning')
CELL = {15: 'cell2_goal_H30_R15', 9: 'cell3_goal_H30_R9', 6: 'cell6_goal_H30_R6'}
TOL_T, TOL_W = 0.1, 0.5

def rows(p):
    return list(csv.DictReader(open(p)))

def flags(r):
    pos = float(r['err_theta_at_target']) < TOL_T
    vel = float(r['err_omega_at_target']) < TOL_W
    return {'position': pos, 'velocity': vel, 'both': pos and vel}

def key(r):
    return (r['ep'], r['start_idx'], r['goal_idx'], r['planner_seed'])

def rate(rs, c):
    return sum(flags(r)[c] for r in rs) / len(rs)

def boot(rs, c, n=4000, seed=0):
    """IC 95 % en rééchantillonnant les 50 épisodes (les 3 graines du planificateur d'un épisode restent ensemble)."""
    eps = {}
    for r in rs: eps.setdefault(r['ep'] + '/' + r['start_idx'], []).append(flags(r)[c])
    ks = list(eps); rnd = random.Random(seed); out = []
    for _ in range(n):
        s = [x for k in (rnd.choice(ks) for _ in ks) for x in eps[k]]
        out.append(sum(s) / len(s))
    out.sort(); return out[int(.025 * n)], out[int(.975 * n)]

def per_episode(rs, c):
    """Taux de succès par épisode (moyenne sur les graines du planificateur)."""
    eps = {}
    for r in rs: eps.setdefault((r['ep'], r['start_idx'], r['goal_idx']), []).append(flags(r)[c])
    return {k: sum(v) / len(v) for k, v in eps.items()}

def corr(a, b):
    ks = sorted(set(a) & set(b)); x = [a[k] for k in ks]; y = [b[k] for k in ks]
    if st.pstdev(x) == 0 or st.pstdev(y) == 0: return float('nan'), len(ks)
    return st.correlation(x, y), len(ks)

out = {}
for arm in ('a0q', 'b0s'):
    for R, cell in CELL.items():
        ours_p = OURS / cell / f'{arm}_s0' / 'swingup_episodes.csv'
        if not ours_p.exists(): continue
        o = rows(ours_p)
        papers = [rows(PAPER / cell / f'{arm}_s{s}' / 'swingup_episodes.csv') for s in range(3)]
        for c in ('position', 'velocity', 'both'):
            pr = [rate(p, c) for p in papers]
            by_seed = [rate([r for r in o if r['planner_seed'] == str(s)], c) for s in range(3)]
            lo, hi = boot(o, c)
            # accord par épisode : nous contre chaque graine du papier, et graines du papier entre elles
            pe_o = per_episode(o, c); pe_p = [per_episode(p, c) for p in papers]
            r_us = [corr(pe_o, q)[0] for q in pe_p]
            r_pp = [corr(pe_p[i], pe_p[j])[0] for i, j in ((0, 1), (0, 2), (1, 2))]
            same_keys = len(set(map(key, o)) & set(map(key, papers[0])))
            floor = sum(int(r['zero_success']) for r in o) / len(o)
            out[f'{arm} R={R} {c}'] = dict(nous=round(rate(o, c), 3), ic95=(round(lo, 3), round(hi, 3)),
                par_graine_planif=[round(x, 3) for x in by_seed], papier_graines=[round(x, 3) for x in pr],
                papier_moy=round(st.mean(pr), 3), papier_et=round(st.pstdev(pr), 3),
                corr_episodes_nous_papier=[round(x, 2) for x in r_us], corr_episodes_papier_entre_eux=[round(x, 2) for x in r_pp],
                episodes_communs=same_keys, plancher_u0_both=round(floor, 3))
json.dump(out, open('reports/j0_analyse/table2_detail.json', 'w'), indent=1, ensure_ascii=False)
for k, v in out.items(): print(k, v)
