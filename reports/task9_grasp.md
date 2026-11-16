# Tâche 9 : GRASP sur l'oracle

Règles : JOURNAL.md, 16/11, tâche 9. Forme « échéance », λ = 0,1, sans bruit, 20 départs par horizon, graines du planificateur 0 et 1. Pas : pas de prédicteur par épisode (rétropropagation comptée deux fois), compteur `planning/budget.py`. Secondes : 20 épisodes d'un horizon sur un cœur du Mac (indicatif).

## Règle 7 : budget 1

| Réglage | Graine | Tenu H = 9 | Tenu H = 21 | Tenu H = 42 | Tenu H = 81 | Tenu /80 | Levé /80 | Pas par épisode (H = 42) | Secondes (H = 42) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GRASP 1 départ(s), cycles (10, 3) de 32 + 8 pas, pas officiels | 0 | 0/20 | 0/20 | 20/20 | 20/20 | 40 | 40 | 1.35e+05 | 46 |
| GRASP 1 départ(s), cycles (10, 3) de 32 + 8 pas, pas officiels | 1 | 0/20 | 0/20 | 20/20 | 20/20 | 40 | 40 | 1.35e+05 | 145 |
| GRASP 1 départ(s), cycles (20, 6) de 16 + 4 pas, pas officiels | 0 | 0/20 | 0/20 | 20/20 | 20/20 | 40 | 40 | 1.35e+05 | 185 |
| GRASP 1 départ(s), cycles (20, 6) de 16 + 4 pas, pas officiels | 1 | 0/20 | 0/20 | 20/20 | 20/20 | 40 | 40 | 1.35e+05 | 140 |
| GRASP 1 départ(s), cycles (40, 12) de 8 + 2 pas, pas officiels | 0 | 0/20 | 0/20 | 20/20 | 20/20 | 40 | 40 | 1.35e+05 | 151 |
| GRASP 1 départ(s), cycles (40, 12) de 8 + 2 pas, pas officiels | 1 | 0/20 | 0/20 | 20/20 | 20/20 | 40 | 40 | 1.35e+05 | 139 |
| GRASP 2 départ(s), cycles (10, 3) de 16 + 4 pas, pas officiels | 0 | 0/20 | 2/20 | 8/20 | 20/20 | 30 | 31 | 1.35e+05 | 84 |
| GRASP 2 départ(s), cycles (10, 3) de 16 + 4 pas, pas officiels | 1 | 1/20 | 1/20 | 10/20 | 20/20 | 32 | 33 | 1.35e+05 | 69 |
| GRASP 2 départ(s), cycles (20, 6) de 8 + 2 pas, pas officiels | 0 | 0/20 | 2/20 | 6/20 | 20/20 | 28 | 28 | 1.35e+05 | 100 |
| GRASP 2 départ(s), cycles (20, 6) de 8 + 2 pas, pas officiels | 1 | 1/20 | 2/20 | 9/20 | 20/20 | 32 | 33 | 1.35e+05 | 87 |
| GRASP 2 départ(s), cycles (40, 12) de 4 + 1 pas, pas officiels | 0 | 0/20 | 2/20 | 8/20 | 20/20 | 30 | 31 | 1.35e+05 | 89 |
| GRASP 2 départ(s), cycles (40, 12) de 4 + 1 pas, pas officiels | 1 | 1/20 | 2/20 | 11/20 | 20/20 | 34 | 34 | 1.35e+05 | 73 |
| GRASP 4 départ(s), cycles (10, 3) de 8 + 2 pas, pas officiels | 0 | 2/20 | 6/20 | 14/20 | 20/20 | 42 | 45 | 1.36e+05 | 43 |
| GRASP 4 départ(s), cycles (10, 3) de 8 + 2 pas, pas officiels | 1 | 1/20 | 1/20 | 6/20 | 19/20 | 27 | 29 | 1.36e+05 | 40 |
| GRASP 4 départ(s), cycles (20, 6) de 4 + 1 pas, pas officiels | 0 | 2/20 | 1/20 | 9/20 | 20/20 | 32 | 35 | 1.36e+05 | 37 |
| GRASP 4 départ(s), cycles (20, 6) de 4 + 1 pas, pas officiels | 1 | 1/20 | 1/20 | 5/20 | 20/20 | 27 | 29 | 1.36e+05 | 42 |
| GRASP 8 départ(s), cycles (10, 3) de 4 + 1 pas, pas officiels | 0 | 3/20 | 5/20 | 10/20 | 17/20 | 35 | 41 | 1.37e+05 | 6 |
| GRASP 8 départ(s), cycles (10, 3) de 4 + 1 pas, pas officiels | 1 | 3/20 | 4/20 | 8/20 | 19/20 | 34 | 43 | 1.37e+05 | 19 |
| GRASP 1 départ(s), cycles (10, 3) de 32 + 8 pas, pas × u_max | 0 | 0/20 | 13/20 | 20/20 | 20/20 | 53 | 53 | 1.35e+05 | 215 |
| GRASP 1 départ(s), cycles (10, 3) de 32 + 8 pas, pas × u_max | 1 | 0/20 | 12/20 | 20/20 | 20/20 | 52 | 52 | 1.35e+05 | 217 |
| GRASP 1 départ(s), cycles (20, 6) de 16 + 4 pas, pas × u_max | 0 | 0/20 | 11/20 | 20/20 | 20/20 | 51 | 51 | 1.35e+05 | 217 |
| GRASP 1 départ(s), cycles (20, 6) de 16 + 4 pas, pas × u_max | 1 | 0/20 | 11/20 | 20/20 | 20/20 | 51 | 51 | 1.35e+05 | 173 |
| GRASP 1 départ(s), cycles (40, 12) de 8 + 2 pas, pas × u_max | 0 | 0/20 | 11/20 | 20/20 | 20/20 | 51 | 51 | 1.35e+05 | 217 |
| GRASP 1 départ(s), cycles (40, 12) de 8 + 2 pas, pas × u_max | 1 | 0/20 | 11/20 | 20/20 | 20/20 | 51 | 51 | 1.35e+05 | 133 |
| GRASP 2 départ(s), cycles (10, 3) de 16 + 4 pas, pas × u_max | 0 | 0/20 | 10/20 | 20/20 | 20/20 | 50 | 50 | 1.35e+05 | 89 |
| GRASP 2 départ(s), cycles (10, 3) de 16 + 4 pas, pas × u_max | 1 | 0/20 | 12/20 | 20/20 | 20/20 | 52 | 52 | 1.35e+05 | 101 |
| GRASP 2 départ(s), cycles (20, 6) de 8 + 2 pas, pas × u_max | 0 | 0/20 | 11/20 | 20/20 | 20/20 | 51 | 51 | 1.35e+05 | 132 |
| GRASP 2 départ(s), cycles (20, 6) de 8 + 2 pas, pas × u_max | 1 | 0/20 | 12/20 | 20/20 | 20/20 | 52 | 52 | 1.35e+05 | 133 |
| GRASP 2 départ(s), cycles (40, 12) de 4 + 1 pas, pas × u_max | 0 | 0/20 | 10/20 | 20/20 | 20/20 | 50 | 50 | 1.35e+05 | 134 |
| GRASP 2 départ(s), cycles (40, 12) de 4 + 1 pas, pas × u_max | 1 | 0/20 | 12/20 | 20/20 | 20/20 | 52 | 52 | 1.35e+05 | 79 |
| GRASP 4 départ(s), cycles (10, 3) de 8 + 2 pas, pas × u_max | 0 | 4/20 | 8/20 | 20/20 | 20/20 | 52 | 52 | 1.36e+05 | 52 |
| GRASP 4 départ(s), cycles (10, 3) de 8 + 2 pas, pas × u_max | 1 | 3/20 | 3/20 | 20/20 | 20/20 | 46 | 47 | 1.36e+05 | 36 |
| GRASP 4 départ(s), cycles (20, 6) de 4 + 1 pas, pas × u_max | 0 | 3/20 | 9/20 | 20/20 | 20/20 | 52 | 53 | 1.36e+05 | 51 |
| GRASP 4 départ(s), cycles (20, 6) de 4 + 1 pas, pas × u_max | 1 | 2/20 | 3/20 | 20/20 | 20/20 | 45 | 45 | 1.36e+05 | 58 |
| GRASP 8 départ(s), cycles (10, 3) de 4 + 1 pas, pas × u_max | 0 | 2/20 | 10/20 | 19/20 | 20/20 | 51 | 52 | 1.37e+05 | 17 |
| GRASP 8 départ(s), cycles (10, 3) de 4 + 1 pas, pas × u_max | 1 | 1/20 | 3/20 | 18/20 | 20/20 | 42 | 44 | 1.37e+05 | 25 |

**Règle 7, retenu : GRASP 1 départ(s), cycles (10, 3) de 32 + 8 pas, pas × u_max** (tenu 105/160).

## Pour information : réglage du code officiel (2,25 et 7,5 fois le budget)

| Réglage | Graine | Tenu H = 9 | Tenu H = 21 | Tenu H = 42 | Tenu H = 81 | Tenu /80 | Levé /80 | Pas par épisode (H = 42) | Secondes (H = 42) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GRASP 1 départ(s), cycles (15, 15) de 50 + 10 pas, pas officiels | 0 | 0/20 | 13/20 | 20/20 | 20/20 | 53 | 54 | 7.45e+05 | 607 |
| GRASP 1 départ(s), cycles (15, 15) de 50 + 10 pas, pas officiels | 1 | 0/20 | 15/20 | 20/20 | 20/20 | 55 | 56 | 7.45e+05 | 278 |

## Effort médian des levés, graine 0 (N²·m²·s)

| Réglage | H = 9 | H = 21 | H = 42 | H = 81 |
| --- | --- | --- | --- | --- |
| GRASP 1 départ(s), cycles (10, 3) de 32 + 8 pas, pas × u_max | — | 39.1 (13) | 37.4 (20) | 52.9 (20) |
| GRASP 1 départ(s), cycles (15, 15) de 50 + 10 pas, pas officiels | — | 83.3 (14) | 38.3 (20) | 73.0 (20) |


## Règle 8 : budgets ¼ et 4

### Budget ¼

| Réglage | Graine | Tenu H = 9 | Tenu H = 21 | Tenu H = 42 | Tenu H = 81 | Tenu /80 | Levé /80 | Pas par épisode (H = 42) | Secondes (H = 42) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GRASP 1 départ(s), cycles (10, 3) de 8 + 2 pas, pas × u_max | 0 | 0/20 | 0/20 | 20/20 | 20/20 | 40 | 40 | 3.39e+04 | 24 |
| GRASP 1 départ(s), cycles (10, 3) de 8 + 2 pas, pas × u_max | 1 | 0/20 | 0/20 | 20/20 | 20/20 | 40 | 40 | 3.39e+04 | 24 |
| GRASP 1 départ(s), cycles (20, 6) de 4 + 1 pas, pas × u_max | 0 | 0/20 | 0/20 | 19/20 | 20/20 | 39 | 39 | 3.39e+04 | 25 |
| GRASP 1 départ(s), cycles (20, 6) de 4 + 1 pas, pas × u_max | 1 | 0/20 | 0/20 | 20/20 | 20/20 | 40 | 40 | 3.39e+04 | 25 |
| GRASP 2 départ(s), cycles (10, 3) de 4 + 1 pas, pas × u_max | 0 | 0/20 | 0/20 | 8/20 | 18/20 | 26 | 29 | 3.42e+04 | 12 |
| GRASP 2 départ(s), cycles (10, 3) de 4 + 1 pas, pas × u_max | 1 | 0/20 | 0/20 | 9/20 | 18/20 | 27 | 30 | 3.42e+04 | 12 |

**Règle 8, retenu au budget ¼ : GRASP 1 départ(s), cycles (10, 3) de 8 + 2 pas, pas × u_max** (tenu 80/160).

### Budget 4

| Réglage | Graine | Tenu H = 9 | Tenu H = 21 | Tenu H = 42 | Tenu H = 81 | Tenu /80 | Levé /80 | Pas par épisode (H = 42) | Secondes (H = 42) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GRASP 1 départ(s), cycles (10, 3) de 128 + 32 pas, pas × u_max | 0 | 0/20 | 9/20 | 18/20 | 20/20 | 47 | 47 | 5.39e+05 | 377 |
| GRASP 1 départ(s), cycles (10, 3) de 128 + 32 pas, pas × u_max | 1 | 0/20 | 9/20 | 20/20 | 20/20 | 49 | 49 | 5.39e+05 | 379 |
| GRASP 1 départ(s), cycles (40, 12) de 32 + 8 pas, pas × u_max | 0 | 0/20 | 15/20 | 20/20 | 20/20 | 55 | 55 | 5.39e+05 | 417 |
| GRASP 1 départ(s), cycles (40, 12) de 32 + 8 pas, pas × u_max | 1 | 0/20 | 16/20 | 20/20 | 20/20 | 56 | 56 | 5.39e+05 | 421 |
| GRASP 4 départ(s), cycles (10, 3) de 32 + 8 pas, pas × u_max | 0 | 0/20 | 17/20 | 20/20 | 20/20 | 57 | 58 | 5.4e+05 | 103 |
| GRASP 4 départ(s), cycles (10, 3) de 32 + 8 pas, pas × u_max | 1 | 0/20 | 17/20 | 20/20 | 20/20 | 57 | 57 | 5.4e+05 | 103 |
| GRASP 4 départ(s), cycles (40, 12) de 8 + 2 pas, pas × u_max | 0 | 0/20 | 15/20 | 20/20 | 20/20 | 55 | 56 | 5.4e+05 | 93 |
| GRASP 4 départ(s), cycles (40, 12) de 8 + 2 pas, pas × u_max | 1 | 0/20 | 15/20 | 20/20 | 20/20 | 55 | 55 | 5.4e+05 | 94 |
| GRASP 16 départ(s), cycles (10, 3) de 8 + 2 pas, pas × u_max | 0 | 0/20 | 8/20 | 20/20 | 20/20 | 48 | 48 | 5.43e+05 | 38 |
| GRASP 16 départ(s), cycles (10, 3) de 8 + 2 pas, pas × u_max | 1 | 0/20 | 8/20 | 20/20 | 20/20 | 48 | 50 | 5.43e+05 | 48 |
| GRASP 16 départ(s), cycles (20, 6) de 4 + 1 pas, pas × u_max | 0 | 2/20 | 11/20 | 20/20 | 20/20 | 53 | 54 | 5.43e+05 | 40 |
| GRASP 16 départ(s), cycles (20, 6) de 4 + 1 pas, pas × u_max | 1 | 0/20 | 9/20 | 20/20 | 20/20 | 49 | 49 | 5.43e+05 | 40 |
| GRASP 32 départ(s), cycles (10, 3) de 4 + 1 pas, pas × u_max | 0 | 1/20 | 4/20 | 20/20 | 20/20 | 45 | 46 | 5.47e+05 | 22 |
| GRASP 32 départ(s), cycles (10, 3) de 4 + 1 pas, pas × u_max | 1 | 0/20 | 6/20 | 20/20 | 20/20 | 46 | 49 | 5.47e+05 | 24 |

**Règle 8, retenu au budget 4 : GRASP 4 départ(s), cycles (10, 3) de 32 + 8 pas, pas × u_max** (tenu 114/160).
