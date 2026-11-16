# Tâche 7 : instruments sur les modèles de fumée

**Fumée, pas un résultat.** 200 pas d'entraînement, graine 0, jeu « pendule faible ». Ces chiffres vérifient que chaque instrument tourne de bout en bout sur un vrai point de sauvegarde ; aucun n'est rapporté ni ne fige une valeur (protocole, « Ce qui ne compte pas »). Règles : JOURNAL.md, 16/11, tâche 7.

| Bras | images / couples passés / retard | σ_min | plafonnées (position / vitesse) | sonde : angle (rad) / ω (rad/s) | durée (s) |
| --- | --- | --- | --- | --- | --- |
| a0q | 4 / 0 / 0 | 0.0488 | 0% / 0% | 0.019 / 0.506 | 49.4 |
| b0s | 3 / 2 / 0 | 0.081 | 0% / 0% | 0.032 / 0.661 | 65.4 |
| b3f | 5 / 3 / 1 | 0.0805 | 0% / 0% | 0.034 / 0.655 | 74.4 |

## Gramien physique : rapport de la trace au modèle sur l'oracle

| Bras | plan | H = 9 | H = 21 | H = 42 | H = 81 |
| --- | --- | --- | --- | --- | --- |
| a0q | zero | 1.97e-05 | 4.17e-05 | 0.000108 | 0.000172 |
| a0q | random | 0.000985 | 0.000478 | 0.000565 | 0.000263 |
| a0q | optimum |  |  | 1.92e-05 |  |
| b0s | zero | 0.173 | 0.105 | 0.0533 | 0.0276 |
| b0s | random | 0.174 | 0.098 | 0.0268 | 0.00305 |
| b0s | optimum |  |  | 0.00132 |  |
| b3f | zero | 0.116 | 0.0663 | 0.0335 | 0.0174 |
| b3f | random | 0.0922 | 0.0559 | 0.0179 | 0.0012 |
| b3f | optimum |  |  | 0.000759 |  |

## Fidélité des sensibilités (plan nul)

| Bras | H | cos, action la plus récente | cos, la plus ancienne | cos médian | rapport des normes médian |
| --- | --- | --- | --- | --- | --- |
| a0q | 9 | 0.19 | -0.95 | -0.44 | 0.00419 |
| a0q | 21 | -0.96 | -0.02 | 0.41 | 0.00573 |
| a0q | 42 | -0.93 | -0.18 | 0.07 | 0.00847 |
| a0q | 81 | -0.94 | 0.82 | 0.17 | 0.0118 |
| b0s | 9 | 0.86 | 0.97 | 0.86 | 0.428 |
| b0s | 21 | 0.82 | 0.45 | 0.81 | 0.0363 |
| b0s | 42 | 0.82 | -0.63 | 0.31 | 0.00104 |
| b0s | 81 | 0.82 | 0.00 | -0.00 | 9.1e-07 |
| b3f | 9 | 0.82 | 0.98 | 0.84 | 0.385 |
| b3f | 21 | 0.77 | 0.20 | 0.77 | 0.0312 |
| b3f | 42 | 0.77 | -0.64 | 0.20 | 0.00111 |
| b3f | 81 | 0.77 | 0.00 | -0.00 | 1.14e-06 |

## Contraction, H = 42 : (1/n) log |det| d'un pas latent, moyenne le long du déroulé

| Bras | plan | full | newest |
| --- | --- | --- | --- |
| a0q | zero | -3.87e-10 | — |
| a0q | random | -1.32e-10 | — |
| b0s | zero | -3.13 | -1.57 |
| b0s | random | -2.97 | -1.57 |
| b3f | zero | -3.1 | -1.52 |
| b3f | random | -2.98 | -1.52 |
