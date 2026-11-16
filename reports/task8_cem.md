# Tâche 8 : CEM sur l'oracle

Règles : JOURNAL.md, 16/11, tâche 8. Forme « échéance », λ = 0,1, sans bruit, 20 départs par horizon. Pas : pas de prédicteur par épisode (rétropropagation comptée deux fois), compteur `planning/budget.py`. Secondes : temps de calcul des 20 épisodes d'un horizon sur un cœur du Mac (indicatif).

| Planificateur | Tenu H = 9 | Tenu H = 21 | Tenu H = 42 | Tenu H = 81 | Tenu /80 | Levé /80 | Pas par épisode (H = 42) | Secondes (H = 42) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CEM 12 candidats, 2 élites, itérations (100, 30) | 2/20 | 4/20 | 18/20 | 20/20 | 44 | 46 | 1.35e+05 | 30 |
| CEM 24 candidats, 2 élites, itérations (50, 15) | 4/20 | 7/20 | 19/20 | 20/20 | 50 | 51 | 1.35e+05 | 20 |
| CEM 40 candidats, 4 élites, itérations (30, 9) | 0/20 | 10/20 | 20/20 | 20/20 | 50 | 51 | 1.35e+05 | 15 |
| CEM 60 candidats, 6 élites, itérations (20, 6) | 0/20 | 13/20 | 20/20 | 20/20 | 53 | 56 | 1.35e+05 | 8 |
| CEM 120 candidats, 12 élites, itérations (10, 3) | 0/20 | 13/20 | 20/20 | 20/20 | 53 | 54 | 1.35e+05 | 8 |
| CEM 300 candidats, 30 élites, itérations (30, 30) | 0/20 | 13/20 | 20/20 | 20/20 | 53 | 54 | 2.48e+06 | 95 |
| gradient (Adam pas 0.2, itérations (50, 15)) | 0/20 | 18/20 | 20/20 | 20/20 | 58 | 58 | 1.37e+05 | 61 |

**Règle 4, retenu : CEM 120 candidats, 12 élites, itérations (10, 3).**

## Effort médian des levés (N²·m²·s)

| Planificateur | H = 9 | H = 21 | H = 42 | H = 81 |
| --- | --- | --- | --- | --- |
| CEM 120 candidats, 12 élites, itérations (10, 3) | — | 41.0 (14) | 30.9 (20) | 27.1 (20) |
| CEM 300 candidats, 30 élites, itérations (30, 30) | — | 41.0 (14) | 26.4 (20) | 20.2 (20) |
| gradient (Adam pas 0.2, itérations (50, 15)) | — | 56.4 (18) | 30.4 (20) | 44.9 (20) |

## Règle 5 : répartition aux budgets ¼ et 4

| Budget | Planificateur | Tenu H = 9 | Tenu H = 21 | Tenu H = 42 | Tenu H = 81 | Tenu /80 | Levé /80 | Pas par épisode (H = 42) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ¼ | gradient 1 départs, itérations (100, 30) | 0/20 | 11/20 | 19/20 | 19/20 | 49 | 51 | 3.39e+04 |
| ¼ | gradient 2 départs, itérations (50, 15) | 1/20 | 15/20 | 20/20 | 20/20 | 56 | 57 | 3.42e+04 |
| ¼ | gradient 5 départs, itérations (20, 6) | 7/20 | 14/20 | 20/20 | 20/20 | 61 | 65 | 3.5e+04 |
| ¼ | gradient 10 départs, itérations (10, 3) | 8/20 | 11/20 | 20/20 | 20/20 | 59 | 61 | 3.64e+04 |
| ¼ | CEM 6 candidats, 2 élites, itérations (50, 15) | 0/20 | 1/20 | 13/20 | 17/20 | 31 | 37 | 3.37e+04 |
| ¼ | CEM 10 candidats, 2 élites, itérations (30, 9) | 2/20 | 6/20 | 16/20 | 20/20 | 44 | 48 | 3.37e+04 |
| ¼ | CEM 15 candidats, 2 élites, itérations (20, 6) | 3/20 | 6/20 | 20/20 | 20/20 | 49 | 49 | 3.37e+04 |
| ¼ | CEM 30 candidats, 3 élites, itérations (10, 3) | 0/20 | 11/20 | 20/20 | 20/20 | 51 | 51 | 3.37e+04 |
| 4 | gradient 16 départs, itérations (100, 30) | 0/20 | 17/20 | 20/20 | 20/20 | 57 | 57 | 5.43e+05 |
| 4 | gradient 32 départs, itérations (50, 15) | 0/20 | 16/20 | 20/20 | 20/20 | 56 | 56 | 5.47e+05 |
| 4 | gradient 40 départs, itérations (40, 12) | 0/20 | 17/20 | 20/20 | 20/20 | 57 | 57 | 5.5e+05 |
| 4 | gradient 80 départs, itérations (20, 6) | 0/20 | 13/20 | 20/20 | 20/20 | 53 | 53 | 5.61e+05 |
| 4 | gradient 160 départs, itérations (10, 3) | 0/20 | 12/20 | 20/20 | 20/20 | 52 | 52 | 5.83e+05 |
| 4 | CEM 48 candidats, 5 élites, itérations (100, 30) | 0/20 | 9/20 | 20/20 | 20/20 | 49 | 49 | 5.39e+05 |
| 4 | CEM 96 candidats, 10 élites, itérations (50, 15) | 0/20 | 15/20 | 20/20 | 20/20 | 55 | 55 | 5.39e+05 |
| 4 | CEM 160 candidats, 16 élites, itérations (30, 9) | 0/20 | 14/20 | 20/20 | 20/20 | 54 | 54 | 5.39e+05 |
| 4 | CEM 240 candidats, 24 élites, itérations (20, 6) | 0/20 | 15/20 | 20/20 | 20/20 | 55 | 56 | 5.39e+05 |
| 4 | CEM 480 candidats, 48 élites, itérations (10, 3) | 0/20 | 17/20 | 20/20 | 20/20 | 57 | 58 | 5.39e+05 |

**Règle 5, retenu au budget ¼ : gradient 5 départs, itérations (20, 6).**
**Règle 5, retenu au budget ¼ : CEM 30 candidats, 3 élites, itérations (10, 3).**
**Règle 5, retenu au budget 4 : gradient 40 départs, itérations (40, 12).**
**Règle 5, retenu au budget 4 : CEM 480 candidats, 48 élites, itérations (10, 3).**

## Règle 6 : gradient au budget 1, départs contre itérations, graines 0 et 1

| Planificateur | Graine | Tenu H = 9 | Tenu H = 21 | Tenu H = 42 | Tenu H = 81 | Tenu /80 | Levé /80 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gradient 4 départs, itérations (100, 30) | 0 | 0/20 | 14/20 | 20/20 | 20/20 | 54 | 54 |
| gradient 5 départs, itérations (80, 24) | 0 | 0/20 | 16/20 | 20/20 | 20/20 | 56 | 57 |
| gradient 8 départs, itérations (50, 15) | 0 | 0/20 | 18/20 | 20/20 | 20/20 | 58 | 58 |
| gradient 10 départs, itérations (40, 12) | 0 | 0/20 | 15/20 | 20/20 | 20/20 | 55 | 56 |
| gradient 20 départs, itérations (20, 6) | 0 | 2/20 | 15/20 | 20/20 | 20/20 | 57 | 58 |
| gradient 40 départs, itérations (10, 3) | 0 | 1/20 | 6/20 | 20/20 | 20/20 | 47 | 49 |
| gradient 4 départs, itérations (100, 30) | 1 | 0/20 | 14/20 | 20/20 | 20/20 | 54 | 55 |
| gradient 5 départs, itérations (80, 24) | 1 | 0/20 | 17/20 | 20/20 | 20/20 | 57 | 58 |
| gradient 8 départs, itérations (50, 15) | 1 | 0/20 | 17/20 | 20/20 | 20/20 | 57 | 57 |
| gradient 10 départs, itérations (40, 12) | 1 | 3/20 | 16/20 | 20/20 | 20/20 | 59 | 59 |
| gradient 20 départs, itérations (20, 6) | 1 | 1/20 | 15/20 | 20/20 | 20/20 | 56 | 58 |
| gradient 40 départs, itérations (10, 3) | 1 | 0/20 | 12/20 | 20/20 | 20/20 | 52 | 52 |
