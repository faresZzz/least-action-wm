"""Erreur de la sonde le long du déroulé (k pas), partie test : les 3 graines du papier et, s'ils existent, nos vrais
points de J0 (refaits sur L40S le 17/11, runs/j0_rollout/results ; les sorties de la porte du 16/11 étaient perdues sur
Modal, et les fichiers de l'essai de fumée, dans runs/j0_smoke/lehami_results_fumee/, ne mesurent pas nos modèles).
Ajoute le R² latent de nos déroulés (rollout_metrics.csv : r2_q, r2_p), que le papier ne publie pas pour ce jeu."""
import csv, json, os, statistics as st
OURS = 'runs/j0_rollout/results'
P = 'third_party/LeHami/paper_figures/data/actuated_pendulum/probe_metrics'
K = [0, 1, 5, 10, 20, 30, 40, 50, 60, 76]
cols = ['mae_theta', 'r2_omega', 'mae_theta__knn_gt', 'r2_omega__knn_gt']

def load(path):
    return {int(r['k']): r for r in csv.DictReader(open(path)) if r['split'] == 'test'}

out = {}
for ours, paper in [('j0_a0q_s0', 'exp079_a0q_lehami'), ('j0_b0s_s0', 'exp072_b0s_lewm')]:
    ps = [load(f'{P}/{paper}_s{s}.csv') for s in range(3)]
    o = load(f'{OURS}/{ours}/probe_metrics.csv') if os.path.exists(f'{OURS}/{ours}/probe_metrics.csv') else None
    print(f'== {ours} (papier : {paper}, k max {max(ps[0])})')
    for c in cols:
        line = []
        for k in K:
            pv = [float(p[k][c]) for p in ps if k in p]
            nous = f'{float(o[k][c]):.3f} / ' if o and k in o else ''
            line.append(f'k{k}: {nous}{st.mean(pv):.3f}±{st.pstdev(pv):.3f}')
            out.setdefault(ours, {}).setdefault(c, {})[k] = dict(nous=float(o[k][c]) if o and k in o else None,
                                                                papier=[float(x) for x in pv])
        print(' ', c, '(nous / papier)' if o else '(papier)', ' | '.join(line))
    rm = f'{OURS}/{ours}/rollout_metrics.csv'
    if os.path.exists(rm):
        r = load(rm)
        for c in ('r2_q', 'r2_p'):
            if c in next(iter(r.values())):
                print(' ', c, 'nous', ' | '.join(f'k{k}: {float(r[k][c]):.3f}' for k in K if k in r))
                out[ours][c] = {k: float(r[k][c]) for k in K if k in r}
json.dump(out, open('reports/j0_analyse/deroule.json', 'w'), indent=1)
