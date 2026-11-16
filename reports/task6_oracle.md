# Tâche 6 : boucle fermée sur l'oracle

Règles : JOURNAL.md, 16/11. Colonnes : levé, tenu, effort médian des levés (N²·m²·s), part moyenne de l'énergie du sommet, échecs immobile/approché/autre.

## Règle 2 : forme du coût (pas 0,4, itérations (100, 30), λ = 0,1, sans bruit)

| Condition | Levé | Tenu | Effort | Énergie | Échecs |
| --- | --- | --- | --- | --- | --- |
| fixed, H = 9 | 20/20 | 20/20 | 45.1 | 1.21 | 0/0/0 |
| fixed, H = 21 | 0/20 | 0/20 | nan | 1.76 | 0/16/4 |
| fixed, H = 42 | 0/20 | 0/20 | nan | 0.11 | 2/0/18 |
| fixed, H = 81 | 0/20 | 0/20 | nan | 0.30 | 0/0/20 |
| deadline, H = 9 | 0/20 | 0/20 | nan | 0.79 | 0/0/20 |
| deadline, H = 21 | 15/20 | 15/20 | 43.0 | 1.00 | 0/0/5 |
| deadline, H = 42 | 20/20 | 20/20 | 30.2 | 1.06 | 0/0/0 |
| deadline, H = 81 | 20/20 | 20/20 | 49.8 | 1.08 | 0/0/0 |
| last, H = 9 | 20/20 | 20/20 | 105.2 | 1.00 | 0/0/0 |
| last, H = 21 | 13/20 | 1/20 | 106.1 | 1.88 | 0/7/0 |
| last, H = 42 | 0/20 | 0/20 | nan | 0.50 | 0/2/18 |
| last, H = 81 | 0/20 | 0/20 | nan | 0.51 | 0/1/19 |

Tenu sur 80 épisodes : fixed 20, deadline 55, last 21. **Retenue : deadline.**

## Règle 1 : réglage du planificateur (forme deadline, λ = 0,1, sans bruit)

| Réglage | Tenu /80 | Levé /80 |
| --- | --- | --- |
| adam pas 0.1, itérations (50, 15) | 57 | 58 |
| adam pas 0.1, itérations (100, 30) | 57 | 58 |
| adam pas 0.1, itérations (200, 60) | 55 | 55 |
| adam pas 0.2, itérations (50, 15) | 58 | 58 |
| adam pas 0.2, itérations (100, 30) | 55 | 55 |
| adam pas 0.2, itérations (200, 60) | 53 | 53 |
| adam pas 0.4, itérations (50, 15) | 56 | 56 |
| adam pas 0.4, itérations (100, 30) | 55 | 55 |
| adam pas 0.4, itérations (200, 60) | 57 | 57 |
| adam pas 0.8, itérations (50, 15) | 56 | 56 |
| adam pas 0.8, itérations (100, 30) | 55 | 55 |
| adam pas 0.8, itérations (200, 60) | 56 | 57 |
| lbfgs pas 1.0, itérations (100, 30) | 0 | 21 |

**Retenu : adam, pas 0.2, itérations (50, 15).**

## Règle 3 : oracle bruité et λ = 0 (réglage et forme retenus)

| Condition | Levé | Tenu | Effort | Énergie | Échecs |
| --- | --- | --- | --- | --- | --- |
| bruit 0.0 rad, H = 9 | 0/20 | 0/20 | nan | 0.81 | 0/1/19 |
| bruit 0.0 rad, H = 21 | 18/20 | 18/20 | 56.4 | 1.01 | 0/0/2 |
| bruit 0.0 rad, H = 42 | 20/20 | 20/20 | 30.4 | 1.05 | 0/0/0 |
| bruit 0.0 rad, H = 81 | 20/20 | 20/20 | 44.9 | 1.13 | 0/0/0 |
| bruit 0.011 rad, H = 9 | 0/20 | 0/20 | nan | 0.83 | 0/0/20 |
| bruit 0.011 rad, H = 21 | 16/20 | 16/20 | 45.3 | 1.01 | 0/0/4 |
| bruit 0.011 rad, H = 42 | 20/20 | 20/20 | 31.2 | 1.05 | 0/0/0 |
| bruit 0.011 rad, H = 81 | 20/20 | 20/20 | 43.6 | 1.09 | 0/0/0 |
| bruit 0.068 rad, H = 9 | 0/20 | 0/20 | nan | 0.79 | 0/0/20 |
| bruit 0.068 rad, H = 21 | 10/20 | 5/20 | 85.5 | 1.02 | 0/5/5 |
| bruit 0.068 rad, H = 42 | 13/20 | 4/20 | 41.0 | 1.06 | 0/5/2 |
| bruit 0.068 rad, H = 81 | 12/20 | 2/20 | 42.2 | 1.10 | 0/8/0 |
| λ = 0, H = 9 | 0/20 | 0/20 | nan | 0.80 | 0/0/20 |
| λ = 0, H = 21 | 17/20 | 17/20 | 42.6 | 1.01 | 0/0/3 |
| λ = 0, H = 42 | 20/20 | 20/20 | 33.8 | 1.07 | 0/0/0 |
| λ = 0, H = 81 | 20/20 | 20/20 | 49.9 | 1.13 | 0/0/0 |
| plancher : couple nul | 0/20 | 0/20 | nan | 0.01 | 20/0/0 |
| plancher : couple au hasard | 0/20 | 0/20 | nan | 0.87 | 0/4/16 |

Tenu à 0,068 rad par horizon : [0, 5, 4, 2]. **Niveau du chiffre de tête : tenu.**

## Écart à l'optimum (sans bruit)

| Condition | Levés comparés | Effort / optimum (médiane) | Détour (médiane, demi-oscillations) |
| --- | --- | --- | --- |
| bruit 0.0 rad, H = 21 | 16 | 4.94 | -2 |
| bruit 0.0 rad, H = 42 | 20 | 1.62 | 0 |
| bruit 0.0 rad, H = 81 | 20 | 4.76 | 1 |
| λ = 0, H = 21 | 12 | 4.13 | -2 |
| λ = 0, H = 42 | 20 | 1.69 | 1 |
| λ = 0, H = 81 | 20 | 5.26 | 1 |
