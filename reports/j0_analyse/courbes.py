"""Courbes d'entraînement de J0 lues dans les journaux Modal (tableaux de fin d'époque de Lightning)."""
import json, re, sys
ANSI = re.compile(r'\x1b\[[0-9;]*m')
ROW = re.compile(r'^\|\s*(\S+)\s*\|\s*([-0-9.eE+naninf]+)\s*\|')
out = {}
for run in ('J0_a0q_s0', 'J0_b0s_s0'):
    epochs, cur = [], {}
    for line in open(f'runs/j0_logs/{run}.log', errors='replace'):
        line = ANSI.sub('', line).strip()
        m = ROW.match(line)
        if m and m.group(1).endswith('_epoch'):
            cur[m.group(1)] = float(m.group(2))
        elif re.match(r'\[Epoch \d+/\d+\] done', line) and cur:
            epochs.append(cur); cur = {}
    out[run] = epochs
json.dump(out, open('reports/j0_analyse/courbes.json', 'w'))
for run, ep in out.items():
    print(run, len(ep), 'époques ; clés :', sorted(ep[0])[:30])
    for k in ('validate/pred_loss_epoch',):
        print(' ', k, [round(e.get(k, float('nan')), 4) for e in ep])
