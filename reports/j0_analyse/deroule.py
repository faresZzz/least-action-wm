"""Erreur de la sonde le long du déroulé (k pas), partie test, données du papier seulement (3 graines).
Nos propres mesures du déroulé n'existent pas : sur Modal elles sont restées dans le conteneur (voir j0_analyse.md, point 8) ;
les fichiers de l'essai de fumée sont dans runs/j0_smoke/lehami_results_fumee/ et ne mesurent pas nos vrais modèles."""
import csv, statistics as st
P = 'third_party/LeHami/paper_figures/data/actuated_pendulum/probe_metrics'
K = [0, 1, 5, 10, 20, 30, 40, 50, 60, 75]
def load(path):
    return {int(r['k']): r for r in csv.DictReader(open(path)) if r['split'] == 'test'}
cols = ['mae_theta', 'r2_omega', 'mae_theta__knn_gt', 'r2_omega__knn_gt']
for name, paper in [('LeHami a0q', 'exp079_a0q_lehami'), ('LeWM b0s', 'exp072_b0s_lewm')]:
    ps = [load(f'{P}/{paper}_s{s}.csv') for s in range(3)]
    print(f'== {name}, papier (k max {max(ps[0])})')
    for c in cols:
        line = []
        for k in K:
            pv = [float(p[k][c]) for p in ps if k in p]
            line.append(f'k{k}: {st.mean(pv):.3f}±{st.pstdev(pv):.3f}')
        print(' ', c, ' | '.join(line))
