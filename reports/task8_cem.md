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
