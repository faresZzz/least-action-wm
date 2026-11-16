# Tâche 9 : GRASP sur l'oracle

Règles : JOURNAL.md, 16/11, tâche 9. Forme « échéance », λ = 0,1, sans bruit, 20 départs par horizon, graines du planificateur 0 et 1. Pas : pas de prédicteur par épisode (rétropropagation comptée deux fois), compteur `planning/budget.py`. Secondes : 20 épisodes d'un horizon sur un cœur du Mac (indicatif).

## Règle 7 : budget 1

| Réglage | Graine | Tenu H = 9 | Tenu H = 21 | Tenu H = 42 | Tenu H = 81 | Tenu /80 | Levé /80 | Pas par épisode (H = 42) | Secondes (H = 42) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GRASP 1 départ(s), cycles (10, 3) de 32 + 8 pas, pas officiels | 0 | 0/20 | 0/20 | 20/20 | 20/20 | 40 | 40 | 1.35e+05 | 122 |
| GRASP 1 départ(s), cycles (10, 3) de 32 + 8 pas, pas officiels | 1 | 0/20 | 0/20 | 20/20 | 20/20 | 40 | 40 | 1.35e+05 | 87 |
| GRASP 1 départ(s), cycles (20, 6) de 16 + 4 pas, pas officiels | 0 | 0/20 | 0/20 | 20/20 | 20/20 | 40 | 40 | 1.35e+05 | 96 |
| GRASP 1 départ(s), cycles (20, 6) de 16 + 4 pas, pas officiels | 1 | 0/20 | 0/20 | 20/20 | 20/20 | 40 | 40 | 1.35e+05 | 98 |
| GRASP 1 départ(s), cycles (40, 12) de 8 + 2 pas, pas officiels | 0 | 0/20 | 0/20 | 20/20 | 20/20 | 40 | 40 | 1.35e+05 | 111 |
| GRASP 1 départ(s), cycles (40, 12) de 8 + 2 pas, pas officiels | 1 | 0/20 | 0/20 | 20/20 | 20/20 | 40 | 40 | 1.35e+05 | 88 |
| GRASP 2 départ(s), cycles (10, 3) de 16 + 4 pas, pas officiels | 0 | 0/20 | 2/20 | 8/20 | 20/20 | 30 | 31 | 1.35e+05 | 57 |
| GRASP 2 départ(s), cycles (10, 3) de 16 + 4 pas, pas officiels | 1 | 0/20 | 5/20 | 8/20 | 20/20 | 33 | 33 | 1.35e+05 | 45 |
| GRASP 2 départ(s), cycles (20, 6) de 8 + 2 pas, pas officiels | 0 | 0/20 | 2/20 | 9/20 | 20/20 | 31 | 31 | 1.35e+05 | 88 |
| GRASP 2 départ(s), cycles (20, 6) de 8 + 2 pas, pas officiels | 1 | 1/20 | 3/20 | 13/20 | 20/20 | 37 | 37 | 1.35e+05 | 49 |
| GRASP 2 départ(s), cycles (40, 12) de 4 + 1 pas, pas officiels | 0 | 0/20 | 3/20 | 9/20 | 20/20 | 32 | 32 | 1.35e+05 | 46 |
| GRASP 2 départ(s), cycles (40, 12) de 4 + 1 pas, pas officiels | 1 | 1/20 | 3/20 | 12/20 | 20/20 | 36 | 36 | 1.35e+05 | 44 |
| GRASP 4 départ(s), cycles (10, 3) de 8 + 2 pas, pas officiels | 0 | 2/20 | 5/20 | 12/20 | 20/20 | 39 | 41 | 1.36e+05 | 22 |
| GRASP 4 départ(s), cycles (10, 3) de 8 + 2 pas, pas officiels | 1 | 2/20 | 1/20 | 9/20 | 19/20 | 31 | 33 | 1.36e+05 | 22 |
| GRASP 4 départ(s), cycles (20, 6) de 4 + 1 pas, pas officiels | 0 | 3/20 | 4/20 | 8/20 | 20/20 | 35 | 38 | 1.36e+05 | 23 |
| GRASP 4 départ(s), cycles (20, 6) de 4 + 1 pas, pas officiels | 1 | 2/20 | 1/20 | 6/20 | 19/20 | 28 | 33 | 1.36e+05 | 23 |
| GRASP 8 départ(s), cycles (10, 3) de 4 + 1 pas, pas officiels | 0 | 2/20 | 4/20 | 10/20 | 19/20 | 35 | 39 | 1.37e+05 | 12 |
| GRASP 8 départ(s), cycles (10, 3) de 4 + 1 pas, pas officiels | 1 | 2/20 | 3/20 | 12/20 | 20/20 | 37 | 40 | 1.37e+05 | 12 |
| GRASP 1 départ(s), cycles (10, 3) de 32 + 8 pas, pas × u_max | 0 | 0/20 | 13/20 | 20/20 | 20/20 | 53 | 53 | 1.35e+05 | 86 |
| GRASP 1 départ(s), cycles (10, 3) de 32 + 8 pas, pas × u_max | 1 | 0/20 | 13/20 | 20/20 | 20/20 | 53 | 53 | 1.35e+05 | 84 |
| GRASP 1 départ(s), cycles (20, 6) de 16 + 4 pas, pas × u_max | 0 | 0/20 | 11/20 | 20/20 | 20/20 | 51 | 51 | 1.35e+05 | 127 |
| GRASP 1 départ(s), cycles (20, 6) de 16 + 4 pas, pas × u_max | 1 | 0/20 | 11/20 | 20/20 | 20/20 | 51 | 51 | 1.35e+05 | 85 |
| GRASP 1 départ(s), cycles (40, 12) de 8 + 2 pas, pas × u_max | 0 | 0/20 | 11/20 | 20/20 | 20/20 | 51 | 51 | 1.35e+05 | 124 |
| GRASP 1 départ(s), cycles (40, 12) de 8 + 2 pas, pas × u_max | 1 | 0/20 | 11/20 | 20/20 | 20/20 | 51 | 51 | 1.35e+05 | 90 |
| GRASP 2 départ(s), cycles (10, 3) de 16 + 4 pas, pas × u_max | 0 | 0/20 | 10/20 | 20/20 | 20/20 | 50 | 50 | 1.35e+05 | 45 |
| GRASP 2 départ(s), cycles (10, 3) de 16 + 4 pas, pas × u_max | 1 | 0/20 | 12/20 | 20/20 | 20/20 | 52 | 52 | 1.35e+05 | 45 |
| GRASP 2 départ(s), cycles (20, 6) de 8 + 2 pas, pas × u_max | 0 | 0/20 | 11/20 | 20/20 | 20/20 | 51 | 51 | 1.35e+05 | 44 |
| GRASP 2 départ(s), cycles (20, 6) de 8 + 2 pas, pas × u_max | 1 | 0/20 | 13/20 | 20/20 | 20/20 | 53 | 53 | 1.35e+05 | 46 |
| GRASP 2 départ(s), cycles (40, 12) de 4 + 1 pas, pas × u_max | 0 | 0/20 | 12/20 | 20/20 | 20/20 | 52 | 52 | 1.35e+05 | 79 |
| GRASP 2 départ(s), cycles (40, 12) de 4 + 1 pas, pas × u_max | 1 | 0/20 | 14/20 | 20/20 | 20/20 | 54 | 54 | 1.35e+05 | 85 |
| GRASP 4 départ(s), cycles (10, 3) de 8 + 2 pas, pas × u_max | 0 | 2/20 | 9/20 | 20/20 | 20/20 | 51 | 51 | 1.36e+05 | 24 |
| GRASP 4 départ(s), cycles (10, 3) de 8 + 2 pas, pas × u_max | 1 | 3/20 | 4/20 | 20/20 | 20/20 | 47 | 47 | 1.36e+05 | 25 |
| GRASP 4 départ(s), cycles (20, 6) de 4 + 1 pas, pas × u_max | 0 | 4/20 | 8/20 | 20/20 | 20/20 | 52 | 53 | 1.36e+05 | 24 |
| GRASP 4 départ(s), cycles (20, 6) de 4 + 1 pas, pas × u_max | 1 | 3/20 | 2/20 | 20/20 | 20/20 | 45 | 45 | 1.36e+05 | 55 |
| GRASP 8 départ(s), cycles (10, 3) de 4 + 1 pas, pas × u_max | 0 | 4/20 | 7/20 | 19/20 | 20/20 | 50 | 51 | 1.37e+05 | 13 |
| GRASP 8 départ(s), cycles (10, 3) de 4 + 1 pas, pas × u_max | 1 | 0/20 | 6/20 | 17/20 | 19/20 | 42 | 44 | 1.37e+05 | 24 |

**Règle 7, retenu : GRASP 2 départ(s), cycles (40, 12) de 4 + 1 pas, pas × u_max** (tenu 106/160).

## Pour information : réglage du code officiel (2,25 et 7,5 fois le budget)

| Réglage | Graine | Tenu H = 9 | Tenu H = 21 | Tenu H = 42 | Tenu H = 81 | Tenu /80 | Levé /80 | Pas par épisode (H = 42) | Secondes (H = 42) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GRASP 1 départ(s), cycles (15, 15) de 50 + 10 pas, pas officiels | 0 | 0/20 | 13/20 | 20/20 | 20/20 | 53 | 53 | 7.45e+05 | 319 |
| GRASP 1 départ(s), cycles (15, 15) de 50 + 10 pas, pas officiels | 1 | 0/20 | 12/20 | 20/20 | 20/20 | 52 | 52 | 7.45e+05 | 287 |

## Effort médian des levés, graine 0 (N²·m²·s)

| Réglage | H = 9 | H = 21 | H = 42 | H = 81 |
| --- | --- | --- | --- | --- |
| GRASP 2 départ(s), cycles (40, 12) de 4 + 1 pas, pas × u_max | — | 39.6 (12) | 35.1 (20) | 42.7 (20) |
| GRASP 1 départ(s), cycles (15, 15) de 50 + 10 pas, pas officiels | — | 57.8 (13) | 36.5 (20) | 53.0 (20) |


## Règle 8 : budgets ¼ et 4

### Budget ¼

| Réglage | Graine | Tenu H = 9 | Tenu H = 21 | Tenu H = 42 | Tenu H = 81 | Tenu /80 | Levé /80 | Pas par épisode (H = 42) | Secondes (H = 42) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GRASP 1 départ(s), cycles (10, 3) de 8 + 2 pas, pas × u_max | 0 | 0/20 | 0/20 | 20/20 | 20/20 | 40 | 40 | 3.39e+04 | 35 |
| GRASP 1 départ(s), cycles (10, 3) de 8 + 2 pas, pas × u_max | 1 | 0/20 | 0/20 | 20/20 | 20/20 | 40 | 40 | 3.39e+04 | 35 |
| GRASP 1 départ(s), cycles (20, 6) de 4 + 1 pas, pas × u_max | 0 | 0/20 | 0/20 | 20/20 | 20/20 | 40 | 40 | 3.39e+04 | 36 |
| GRASP 1 départ(s), cycles (20, 6) de 4 + 1 pas, pas × u_max | 1 | 0/20 | 0/20 | 19/20 | 20/20 | 39 | 39 | 3.39e+04 | 35 |
| GRASP 2 départ(s), cycles (10, 3) de 4 + 1 pas, pas × u_max | 0 | 0/20 | 0/20 | 8/20 | 20/20 | 28 | 28 | 3.42e+04 | 18 |
| GRASP 2 départ(s), cycles (10, 3) de 4 + 1 pas, pas × u_max | 1 | 0/20 | 1/20 | 6/20 | 16/20 | 23 | 27 | 3.42e+04 | 18 |

**Règle 8, retenu au budget ¼ : GRASP 1 départ(s), cycles (10, 3) de 8 + 2 pas, pas × u_max** (tenu 80/160).

### Budget 4

| Réglage | Graine | Tenu H = 9 | Tenu H = 21 | Tenu H = 42 | Tenu H = 81 | Tenu /80 | Levé /80 | Pas par épisode (H = 42) | Secondes (H = 42) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GRASP 1 départ(s), cycles (10, 3) de 128 + 32 pas, pas × u_max | 0 | 0/20 | 11/20 | 20/20 | 20/20 | 51 | 51 | 5.39e+05 | 423 |
| GRASP 1 départ(s), cycles (10, 3) de 128 + 32 pas, pas × u_max | 1 | 0/20 | 11/20 | 20/20 | 20/20 | 51 | 51 | 5.39e+05 | 419 |
| GRASP 1 départ(s), cycles (40, 12) de 32 + 8 pas, pas × u_max | 0 | 0/20 | 14/20 | 20/20 | 20/20 | 54 | 55 | 5.39e+05 | 429 |
| GRASP 1 départ(s), cycles (40, 12) de 32 + 8 pas, pas × u_max | 1 | 0/20 | 13/20 | 20/20 | 20/20 | 53 | 54 | 5.39e+05 | 440 |
| GRASP 4 départ(s), cycles (10, 3) de 32 + 8 pas, pas × u_max | 0 | 0/20 | 17/20 | 20/20 | 20/20 | 57 | 57 | 5.4e+05 | 115 |
| GRASP 4 départ(s), cycles (10, 3) de 32 + 8 pas, pas × u_max | 1 | 0/20 | 17/20 | 20/20 | 20/20 | 57 | 57 | 5.4e+05 | 114 |
| GRASP 4 départ(s), cycles (40, 12) de 8 + 2 pas, pas × u_max | 0 | 0/20 | 15/20 | 20/20 | 20/20 | 55 | 55 | 5.4e+05 | 103 |
| GRASP 4 départ(s), cycles (40, 12) de 8 + 2 pas, pas × u_max | 1 | 0/20 | 17/20 | 20/20 | 20/20 | 57 | 57 | 5.4e+05 | 103 |
| GRASP 16 départ(s), cycles (10, 3) de 8 + 2 pas, pas × u_max | 0 | 1/20 | 11/20 | 20/20 | 20/20 | 52 | 52 | 5.43e+05 | 37 |
| GRASP 16 départ(s), cycles (10, 3) de 8 + 2 pas, pas × u_max | 1 | 1/20 | 11/20 | 20/20 | 20/20 | 52 | 52 | 5.43e+05 | 37 |
| GRASP 16 départ(s), cycles (20, 6) de 4 + 1 pas, pas × u_max | 0 | 1/20 | 9/20 | 20/20 | 20/20 | 50 | 50 | 5.43e+05 | 36 |
| GRASP 16 départ(s), cycles (20, 6) de 4 + 1 pas, pas × u_max | 1 | 0/20 | 11/20 | 20/20 | 20/20 | 51 | 51 | 5.43e+05 | 35 |
| GRASP 32 départ(s), cycles (10, 3) de 4 + 1 pas, pas × u_max | 0 | 0/20 | 7/20 | 20/20 | 20/20 | 47 | 47 | 5.47e+05 | 25 |
| GRASP 32 départ(s), cycles (10, 3) de 4 + 1 pas, pas × u_max | 1 | 0/20 | 9/20 | 20/20 | 20/20 | 49 | 50 | 5.47e+05 | 24 |

**Règle 8, retenu au budget 4 : GRASP 4 départ(s), cycles (10, 3) de 32 + 8 pas, pas × u_max** (tenu 114/160).
