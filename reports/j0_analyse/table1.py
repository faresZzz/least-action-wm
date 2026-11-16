"""Table 1 de J0 : notre graine 0 placée parmi les 3 graines du papier (test, k = 0). Écart type d’échantillon (n − 1),
comme la table 1 imprimée ; la table 2 du papier (et table2.py) prend celui de la population."""
import csv, json, statistics as st
P = 'third_party/LeHami/paper_figures/data/actuated_pendulum/capacity_probes.csv'
O = 'runs/j0_eval/capacity_probes.csv'
NAME = {'a0q': 'exp079_a0q_lehami', 'b0s': 'exp072_b0s_lewm'}
pr = [r for r in csv.DictReader(open(P)) if r['split'] == 'test']
orr = [r for r in csv.DictReader(open(O)) if r['split'] == 'test']
out = {}
for arm, pn in NAME.items():
    for k in ('0', '1'):
        for probe in ('ridge', 'knn25', 'mlp'):
            o = [r for r in orr if r['exp'] == f'j0_{arm}_s0' and r['k'] == k and r['probe'] == probe]
            p = [r for r in pr if r['exp'].startswith(pn) and r['k'] == k and r['probe'] == probe]
            if not o or not p: continue
            for m in ('mae_theta_rad', 'mae_omega', 'r2_omega'):
                ps = sorted(float(r[m]) for r in p); v = float(o[0][m])
                rank = sum(x < v for x in ps)  # 0 = sous la plus petite graine du papier, 3 = au-dessus de la plus grande
                out[f'{arm} k{k} {probe} {m}'] = dict(nous=round(v, 4), papier=[round(x, 4) for x in ps],
                    moy=round(st.mean(ps), 4), et=round(st.stdev(ps), 4), rang=rank)  # écart type d’échantillon, comme la table 1 imprimée
json.dump(out, open('reports/j0_analyse/table1_detail.json', 'w'), indent=1)
for k, v in out.items(): print(k, v)
