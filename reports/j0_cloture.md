# Fermer J0 : les trois mesures du protocole et le devis

Règles écrites et commitées avant tout calcul : `JOURNAL.md`, 17/11, « fermer J0 » (commit 0b35475) et « devis ».
Calculs : `scripts/j0_close.py` (Mac, processeur, ≈ 4 min) → `runs/j0_close/j0_close.json` ; fonctions pures dans
`metrics/j0_close.py` et `run/devis.py`, testées dans les deux sens (`tests/test_j0_close.py`, `tests/test_devis.py`,
`tests/test_dynamics.py`). Points de J0 : best.ckpt de a0q (LeHami) et b0s (LeWM), graine 0. Jeu de LeHami, dessiné
avec L_max = 1,4 m (contrôlé image par image contre le jeu).

**Les deux chiffres.** 9 constats ci-dessous ; 4 restent ouverts (constats 3, 6, 7 et 9).

## Mesure 1 : le coût voit-il bien l'état ?

| | σ_min | plafonnées q / z | plafonnées p / Δz | C_angle(0,1 rad) | C_vitesse(0,5 rad/s) | ρ | part du bloc vitesse |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a0q (LeHami) | 0,021 | 0 % | 0 % | 0,0089 | 0,099 | **11,1** | 97 % |
| b0s (LeWM) | 0,045 | 0 % | 0 % | 0,0044 | 0,016 | **3,7** | 47 % |

1. **Aucune coordonnée plafonnée**, dans aucun bloc des deux modèles : la règle du plancher de σ (tâche 7) reste telle
   quelle.
2. **Le poids de la vitesse reste à 1.** ρ vaut 11,1 pour LeHami et 3,7 pour LeWM : une erreur de vitesse au bord de la
   boîte de succès coûte plus qu'une erreur d'angle au bord, chez les deux. ρ(b0s) / ρ(a0q) = 0,33, au-dessus du seuil
   de 0,1. La règle ne se déclenche pas.
3. **Constat imprévu, ouvert : l'image ne voit pas une vitesse de 0,5 rad/s.** Près du haut, la masse se déplace
   d'environ 1 pixel pour 0,056 rad (tige de 17,9 px dans ce jeu). À 0,5 rad/s, elle bouge de 0,05 rad par image :
   moins d'un pixel. Deux images successives peuvent donc être identiques. Chez LeWM, qui lit la vitesse dans la
   différence de ses deux derniers latents, une arrivée en haut à 0,5 rad/s dans un sens coûte exactement autant
   qu'une arrivée à 0,25 rad/s, et dans l'autre sens Δz est nul (coût de vitesse 0). Même effet de grille sur le but :
   l'image à θ = π exactement est identique à celle de π − 0,05, et diffère de 81 pixels de celle de π + 10⁻⁷. Le seuil
   de « tenu » (|ω| < 0,5 rad/s) est donc à la limite de ce que les images montrent. LeHami, qui calcule p sur 4
   images, voit 3 écarts d'image au lieu d'un et s'en tire mieux (part de p : 97 %). **Pour J1** (tige de 25 px,
   0,04 rad par pixel), la marge est un peu meilleure mais du même ordre : à vérifier sur le jeu de J1 avant
   l'évaluation, sans changer le seuil (c'est celui de LeHami).

## Mesure 2 : la rivale « géométrie », erreur à un pas selon la vitesse et l'angle

10 260 instants des 135 épisodes de test, les mêmes pour les deux modèles. R_ω = erreur latente médiane des instants
les plus rapides (|ω| ≥ 5 rad/s) sur celle des plus lents (|ω| < 1), intervalle à 95 % en rééchantillonnant les épisodes.

| | R_ω (latente) | R_ω (angle lu par la sonde) | R_ω (vitesse lue) |
| --- | --- | --- | --- |
| a0q (LeHami) | 1,51 [1,26 ; 1,76] | 1,95 [1,57 ; 2,38] | 1,81 [1,55 ; 2,15] |
| b0s (LeWM) | 4,93 [4,20 ; 5,67] | 1,82 [1,60 ; 2,01] | 2,37 [2,14 ; 2,61] |
| a0q / b0s | **0,31 [0,26 ; 0,35]** | 1,08 [0,89 ; 1,29] | 0,76 [0,64 ; 0,91] |

4. **La rivale est affaiblie sur le pendule de J0** (règle : intervalle de R_ω(a0q) / R_ω(b0s) tout entier sous 1).
   C'est même l'inverse de sa prédiction : l'erreur à un pas de LeWM grandit plus avec la vitesse (× 4,9) que celle
   de LeHami (× 1,5). Lue en angle par la sonde, les deux grandissent pareil (× 1,9 et × 1,8). Elle n'est pas morte :
   elle se rejoue en J3, sur des systèmes non séparables.
5. **Par angle, LeHami se trompe surtout en haut.** Son erreur latente médiane vaut 0,08 en bas et 0,82 en haut (× 10) ;
   celle de LeWM varie peu (0,0035 à 0,0086, × 2,5). Lue par la sonde, l'erreur de vitesse d'un pas de LeHami vaut
   0,37 rad/s en bas et 1,58 rad/s en haut. C'est la région du but. Descriptif, la règle ne décide rien ici ; c'est à
   garder en tête pour lire J1 (et cela pèse dans la question du déroulé supervisé plus long, plus bas).

## Mesure 3 : gramien et fidélité des sensibilités sur les vrais modèles

Pendule de 1 m et 1 kg, départ en bas au repos, horizons 9, 21, 42 et 81 images ; plan nul, plan au hasard, plan
optimal (H = 42). Essai de l'instrument, pas un résultat de J1.

| | sonde : angle (rad) | sonde : ω (rad/s) | lisible ? | trace modèle / oracle (plan nul, H = 9 → 81) | cos de fidélité médian, plan optimal H = 42 |
| --- | --- | --- | --- | --- | --- |
| a0q | 0,061 | **0,66** | **non** (ω > 0,5) | 1,7 · 2,9 · 5,2 · 3,0 | **−0,66** |
| b0s | 0,014 | 0,28 | oui | 0,74 · 1,1 · 1,3 · 1,6 | 1,00 |

6. **L'instrument n'est pas lisible pour LeHami, ouvert.** Sa sonde non linéaire lit ω à 0,66 rad/s près en moyenne,
   au-dessus du seuil de 0,5 de la règle : elle ne peut pas dire si le pendule est dans la boîte de succès. Selon la
   règle, la sonde revient au journal avant J1 (piste : plus d'instants que 2 000, entraînement plus long ; à décider
   et à tester avant J1, pas ici). Les chiffres de LeHami de ce tableau se lisent avec cette réserve.
7. **Un signal à surveiller en J1, ouvert.** Le long du plan optimal (H = 42), les sensibilités de LeHami pointent dans
   le mauvais sens (cosinus médian −0,66 ; rapport des normes 0,42) ; celles de LeWM sont justes (1,00 ; 1,02). Sur le
   plan nul, LeHami reste juste pour les couples récents (cosinus 0,98 à H = 42) et se dégrade pour les plus vieux. Si
   cela tient avec une sonde lisible, un planificateur à gradient sur LeHami suivrait de mauvaises pentes pendant le
   pompage, la phase où le pendule passe vite. Une seule graine, sonde non lisible : c'est un signal, pas un résultat.
8. **L'attendu écrit d'avance se vérifie surtout sur le plan nul.** LeHami : cosinus médian des couples récents contre
   plus vieux que 8 images, 0,97 contre 0,93 (H = 21), 0,98 contre 0,79 (H = 42), 0,74 contre 0,40 (H = 81). Sur le plan
   au hasard, ce n'est pas le cas à H = 21 et 42 (les vieux couples sont même mieux rendus). LeWM : 0,96 à 1,00 presque
   partout, sauf les vieux couples du plan au hasard à H = 81 (0,56). Le gramien de LeWM suit l'oracle (rapport de
   trace 0,7 à 2,0) ; celui de LeHami s'en écarte plus (0,18 à 5,2).

## La question ouverte : allonger le déroulé supervisé (8 → 16 ou 32 pas) ?

9. **À trancher par Captain.** Les deux modèles sont entraînés sur 8 pas de déroulé (vérifié par
   `tests/test_supervised_steps.py`). Pour allonger : l'impulsion de LeHami se perd dès 8 pas (déroulé du 17/11), son
   erreur à un pas est dix fois plus grande en haut qu'en bas (constat 5), et ses sensibilités se dégradent avec l'âge
   des couples et sont fausses sur le plan optimal (constats 7 et 8). Contre : allonger change les modèles de J1 (et
   doit se faire pour les trois bras, sinon la comparaison des jumeaux n'est plus stricte) ; l'entraînement multi-pas
   est justement un confondeur connu de la structure (état de l'art : SALT, le multi-pas aide surtout la structure) ;
   cela coûte plus cher (devis ci-dessous) ; et une partie du signal de LeHami vient d'une sonde non lisible
   (constat 6). **Recommandation : ne pas allonger avant d'avoir refait la sonde de LeHami** (constat 6) et relu les
   constats 7 et 8 avec elle ; si le signal tient, l'allongement entre en J1 comme bras supplémentaire marqué
   « à évaluer », pas en remplacement des réglages du papier.
