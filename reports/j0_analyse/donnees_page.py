"""Données des figures J0 de la page (docs/figures/lawm-fig-j0.js), tirées des fichiers bruts :
nos sorties (runs/j0_eval) et celles des 3 graines du papier (third_party/LeHami/paper_figures/data)."""
import csv, json, statistics as st
from pathlib import Path
PAP = Path('third_party/LeHami/paper_figures/data/actuated_pendulum')
cap_p = [r for r in csv.DictReader(open(PAP / 'capacity_probes.csv')) if r['split'] == 'test' and r['k'] == '0']
cap_o = [r for r in csv.DictReader(open('runs/j0_eval/capacity_probes.csv')) if r['split'] == 'test' and r['k'] == '0']
NAME = {'a0q': 'exp079', 'b0s': 'exp072'}
# valeurs imprimées dans le papier (celles de la porte), en unités du papier
IMPR = {('a0q', 'ridge'): (23.0, 2.0, 1.168, .001, .491, .005), ('a0q', 'knn25'): (6.8, 1.8, .419, .045, .889, .024),
        ('a0q', 'mlp'): (2.9, .4, .184, .019, .987, .004), ('b0s', 'ridge'): (1.4, .1, 2.422, .001, -.014, .001),
        ('b0s', 'knn25'): (1.1, 0., 2.508, .002, -.103, .001), ('b0s', 'mlp'): (1.9, .1, 2.419, .001, -.011, .001)}
cells = []
for arm in ('a0q', 'b0s'):
    for pb in ('ridge', 'knn25', 'mlp'):
        for j, (m, scale, unit) in enumerate((('mae_theta_rad', 100, '10⁻² rad'), ('mae_omega', 1, 'rad/s'), ('r2_omega', 1, ''))):
            ps = [float(r[m]) * scale for r in cap_p if r['exp'].startswith(NAME[arm]) and r['probe'] == pb]
            o = [float(r[m]) * scale for r in cap_o if r['exp'] == f'j0_{arm}_s0' and r['probe'] == pb][0]
            mu, sd = IMPR[(arm, pb)][2 * j:2 * j + 2]
            cells.append(dict(t=1, arm=arm, ligne=pb.replace('knn25', '25-NN').replace('mlp', 'MLP'), mesure=m, unite=unit,
                              nous=o, graines=ps, moy=mu, et=sd, decide=(m == 'r2_omega')))
T2 = {'a0q': {'position': 9, 'velocity': 6, 'both': 6}, 'b0s': {'position': 9, 'velocity': 15, 'both': 9}}
CELL = {15: 'cell2_goal_H30_R15', 9: 'cell3_goal_H30_R9', 6: 'cell6_goal_H30_R6'}
def taux(p, c):
    rs = list(csv.DictReader(open(p)))
    f = lambda r: (float(r['err_theta_at_target']) < .1, float(r['err_omega_at_target']) < .5)
    v = [f(r) for r in rs]
    return sum({'position': a, 'velocity': b, 'both': a and b}[c] for a, b in v) / len(v)
for arm, d in T2.items():
    for c, R in d.items():
        ps = [taux(PAP / 'planning' / CELL[R] / f'{arm}_s{s}' / 'swingup_episodes.csv', c) for s in range(3)]
        o = taux(Path('runs/j0_eval/planning') / CELL[R] / f'{arm}_s0' / 'swingup_episodes.csv', c)
        cells.append(dict(t=2, arm=arm, ligne=f'R = {R}', mesure=c, unite='succès', nous=o, graines=ps,
                          moy=round(st.mean(ps), 3), et=round(st.pstdev(ps), 3), decide=True))
# carte épisode par épisode : taux de succès par épisode (sur 3 graines du planificateur), 4 modèles
def par_ep(p, c):
    out = {}
    for r in csv.DictReader(open(p)):
        a, b = float(r['err_theta_at_target']) < .1, float(r['err_omega_at_target']) < .5
        out.setdefault(int(r['ep']) * 1000 + int(r['start_idx']), []).append({'position': a, 'velocity': b, 'both': a and b}[c])
    return {k: sum(v) for k, v in out.items()}
eps = {}
for arm, c, R in (('a0q', 'velocity', 6), ('b0s', 'position', 9)):
    src = [Path('runs/j0_eval/planning') / CELL[R] / f'{arm}_s0'] + [PAP / 'planning' / CELL[R] / f'{arm}_s{s}' for s in range(3)]
    tab = [par_ep(s / 'swingup_episodes.csv', c) for s in src]
    keys = sorted(tab[0], key=lambda k: -sum(t[k] for t in tab[1:]))
    eps[f'{arm}|{c}|{R}'] = [[t[k] for k in keys] for t in tab]
# déroulé refait sur L40S le 17/11 (runs/j0_rollout) : R² latent (nous) et erreur d'angle du 25-NN (nous et papier), test
der = {}
for e, pn in (('j0_a0q_s0', 'exp079_a0q_lehami'), ('j0_b0s_s0', 'exp072_b0s_lewm')):
    rm = {int(r['k']): r for r in csv.DictReader(open(f'runs/j0_rollout/results/{e}/rollout_metrics.csv')) if r['split'] == 'test'}
    pm = {int(r['k']): r for r in csv.DictReader(open(f'runs/j0_rollout/results/{e}/probe_metrics.csv')) if r['split'] == 'test'}
    pp = [{int(r['k']): r for r in csv.DictReader(open(PAP / 'probe_metrics' / f'{pn}_s{s}.csv')) if r['split'] == 'test'} for s in range(3)]
    ks = sorted(rm)
    der[e[3:6]] = dict(k=ks, r2q=[float(rm[k]['r2_q']) for k in ks],
                       r2p=[float(rm[k]['r2_p']) for k in ks] if 'r2_p' in rm[ks[0]] else None,
                       theta=[float(pm[k]['mae_theta__knn_gt']) for k in ks],
                       theta_pap=[st.mean(float(q[k]['mae_theta__knn_gt']) for q in pp) for k in ks],
                       theta_pap_et=[st.pstdev([float(q[k]['mae_theta__knn_gt']) for q in pp]) for k in ks])
courbes = json.load(open('reports/j0_analyse/courbes.json'))
cour = {r: [e['validate/pred_loss_epoch'] for e in ep] for r, ep in courbes.items()}
json.dump(dict(cases=cells, episodes=eps, courbes=cour, deroule=der), open('reports/j0_analyse/donnees_page.json', 'w'))
for c in cells: print(c['t'], c['arm'], c['ligne'], c['mesure'], round(c['nous'], 4), [round(x, 4) for x in c['graines']], c['moy'], c['et'])
# copie pour la page : un petit fichier de données, régénéré par ce script (ne pas l'éditer à la main)
Path('docs/figures/lawm-j0-donnees.js').write_text(
    '/* Généré par reports/j0_analyse/donnees_page.py à partir des fichiers bruts de J0 et du papier. Ne pas éditer. */\n'
    'window.LAWMJ0 = ' + json.dumps(dict(cases=cells, episodes=eps, courbes=cour, deroule=der), ensure_ascii=False) + ';\n', encoding='utf-8')
