# Fermer J0 : les trois mesures du protocole et le devis

Règles écrites et commitées avant tout calcul : `JOURNAL.md`, 17/11, « fermer J0 » (commit 0b35475) et « devis ».
Calculs : `scripts/j0_close.py` (Mac, processeur, ≈ 4 min) → `runs/j0_close/j0_close.json` ; fonctions pures dans
`metrics/j0_close.py` et `run/devis.py`, testées dans les deux sens (`tests/test_j0_close.py`, `tests/test_devis.py`,
`tests/test_dynamics.py`). Points de J0 : best.ckpt de a0q (LeHami) et b0s (LeWM), graine 0. Jeu de LeHami, dessiné
avec L_max = 1,4 m (contrôlé image par image contre le jeu).

**Les deux chiffres.** 22 constats ; 2 points restent ouverts : la machine de J1 et la porte (détail à la fin).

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
   0,25 rad/s en bas et 0,85 rad/s en haut avec la sonde refaite (0,37 et 1,58 avec l'ancienne). C'est la région du but. Descriptif, la règle ne décide rien ici ; c'est à
   garder en tête pour lire J1 (et cela pèse dans la question du déroulé supervisé plus long, plus bas).

## Mesure 3 : gramien et fidélité des sensibilités sur les vrais modèles

Pendule de 1 m et 1 kg, départ en bas au repos, horizons 9, 21, 42 et 81 images ; plan nul, plan au hasard, plan
optimal (H = 42). Essai de l'instrument, pas un résultat de J1.

| | sonde : angle (rad) | sonde : ω (rad/s) | lisible ? | trace modèle / oracle (plan nul, H = 9 → 81) | cos de fidélité médian, plan optimal H = 42 |
| --- | --- | --- | --- | --- | --- |
| a0q | 0,061 | **0,66** | **non** (ω > 0,5) | 1,7 · 2,9 · 5,2 · 3,0 | **−0,66** |
| b0s | 0,014 | 0,28 | oui | 0,74 · 1,1 · 1,3 · 1,6 | 1,00 |

6. **L'instrument n'était pas lisible pour LeHami : fermé le 17/11 à 13 h 42 (sonde refaite, plus bas).** Sa sonde non linéaire lit ω à 0,66 rad/s près en moyenne,
   au-dessus du seuil de 0,5 de la règle : elle ne peut pas dire si le pendule est dans la boîte de succès. Selon la
   règle, la sonde revient au journal avant J1 (piste : plus d'instants que 2 000, entraînement plus long ; à décider
   et à tester avant J1, pas ici). Les chiffres de LeHami de ce tableau se lisent avec cette réserve.
7. **Un signal à surveiller en J1 (remplacé par le constat 16, avec la sonde refaite).** Le long du plan optimal (H = 42), les sensibilités de LeHami pointent dans
   le mauvais sens (cosinus médian −0,66 ; rapport des normes 0,42) ; celles de LeWM sont justes (1,00 ; 1,02). Sur le
   plan nul, LeHami reste juste pour les couples récents (cosinus 0,98 à H = 42) et se dégrade pour les plus vieux. Si
   cela tient avec une sonde lisible, un planificateur à gradient sur LeHami suivrait de mauvaises pentes pendant le
   pompage, la phase où le pendule passe vite. Une seule graine, sonde non lisible : c'est un signal, pas un résultat.
8. **L'attendu écrit d'avance se vérifie surtout sur le plan nul.** LeHami : cosinus médian des couples récents contre
   plus vieux que 8 images, 0,97 contre 0,93 (H = 21), 0,98 contre 0,79 (H = 42), 0,74 contre 0,40 (H = 81). Sur le plan
   au hasard, ce n'est pas le cas à H = 21 et 42 (les vieux couples sont même mieux rendus). LeWM : 0,96 à 1,00 presque
   partout, sauf les vieux couples du plan au hasard à H = 81 (0,56). Le gramien de LeWM suit l'oracle (rapport de
   trace 0,7 à 2,0) ; celui de LeHami s'en écarte plus (0,18 à 5,2).

### Avec la sonde refaite (17/11, 13 h 42)

Règle écrite et commitée avant le calcul (`JOURNAL.md`, « sonde non linéaire refaite », commit f6a07e6) : même procédure
pour les deux modèles, 250 épisodes d'entraînement (≈ 19 000 instants), erreur mesurée sur les 135 épisodes de
validation, jamais vus. Architecture A (celle de la tâche 7, entraînée plus longtemps) : lisible pour les deux, donc
B n'a pas été essayée. Calcul : `scripts/j0_probe.py` → `runs/j0_close/probe.json`.

| | sonde : angle (rad) | sonde : ω (rad/s) | lisible ? | trace modèle / oracle (plan nul, H = 9 → 81) | cos médian, plan optimal H = 42 |
| --- | --- | --- | --- | --- | --- |
| a0q | 0,025 | **0,33** (avant : 0,66) | **oui** | 1,2 · 1,2 · 1,3 · 0,47 | **−0,95** (avant : −0,66) |
| b0s | 0,012 | 0,20 (avant : 0,28) | oui | 0,84 · 1,1 · 1,2 · 1,4 | 1,00 |

15. **Une bonne part de la mauvaise fidélité de LeHami venait de la sonde.** Avec la sonde lisible, ses sensibilités
    sont justes sur le plan nul et le plan au hasard jusqu'à H = 42 (cosinus médian 0,95 à 1,00 ; avant : 0,47 à 0,98).
    Le constat 8 se refait ainsi : couples récents contre plus vieux que 8 images, 1,00 contre 0,99 (H = 21), 0,99
    contre 0,97 (H = 42), 0,98 contre 0,87 (H = 81), sur le plan nul. L'attendu se vérifie encore, mais faiblement.
16. **Le signal du plan optimal tient, et se renforce : ouvert.** Le long du plan optimal de la vraie physique
    (H = 42), les effets que LeHami prédit pour les vieux couples pointent à l'opposé des vrais (cosinus médian −0,95 ;
    couples récents 0,05 ; rapport des normes 0,58). Ceux de LeWM sont justes (1,00). C'est la phase du pompage, celle
    qui compte pour lever le pendule. Hypothèse non vérifiée : sous ce plan, l'oscillation prédite par LeHami se décale
    d'une demi-période par rapport à la vraie, ce qui retourne le signe de l'effet d'une vieille poussée. Une graine,
    un plan : à remesurer en J1 sur ses 5 graines et ses 20 départs, et à lire à côté des succès du gradient.
17. **À 81 images, le gramien de LeHami tombe sous celui de l'oracle** (0,47 sur le plan nul, 0,12 au hasard), quand
    celui de LeWM reste au-dessus (1,4 et 2,2). À long horizon, LeHami prédit moins d'effet des couples que la physique.

### Les deux dernières vérifications (17/11, 14 h 33, règles écrites avant)

18. **La vitesse de 0,5 rad/s se voit dans les images de J1.** Près du haut, la part de paires d'images successives
    identiques au pixel près vaut 7,5 % sur le jeu de J0 et **0 %** sur celui de J1 (tige plus longue). Le constat 3
    ne touche donc pas J1 au seuil de « tenu » ; à 0,25 rad/s, 35 % des paires restent identiques en J1.
19. **Pourquoi les effets de LeHami pointent à l'envers sur le plan optimal.** Sous ce plan, l'angle que LeHami prédit
    suit le vrai à moins de 0,15 rad pendant 34 images, puis rate la dernière montée : 1,02 rad prédit contre 2,9 vrai à
    l'image 40, et à l'image 42 LeHami voit le pendule retombé en bas (−0,04 rad) quand il arrive en haut (3,04). Selon la règle, l'hypothèse de la demi-période est « soutenue » (écart de 3,08 rad, contre 0,46 pour
    LeWM). Mais ce n'est pas une dérive lente : c'est la montée finale vers le haut que le modèle ne porte pas, là où
    son erreur à un pas est dix fois plus grande (constat 5). Au plan d'analyse de J1.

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

## Le devis, seconde condition de la porte

Règle écrite avant le chronométrage (`JOURNAL.md`, 17/11, « devis »). Deux essais sur L40S, ≈ 0,34 $ en tout
(estimation, pas facture) : le premier (12 h 22) a chronométré une époque de b3f puis manqué de mémoire ; le second
(12 h 41, accord de Captain) a chronométré les primitives des planificateurs des trois modèles en 83 s de calcul.
Calcul : `scripts/j0_devis.py` → `runs/j0_devis/devis.json`. Prix : 2,27 $/h (L40S + 4 cœurs + 16 Go).

| J1 | heures L40S | dollars (Modal) |
| --- | --- | --- |
| Entraînements : 5 graines × (a0q 1,17 h + b0s 1,41 h + b3f 2,45 h) | 25,1 h | **57 $** (65 $ si b3f se comporte comme a0q) |
| Évaluation : 480 conditions + 120 à 360 pour les niveaux de budget, marge + 50 % | 17,1 à 22,0 h | **39 à 50 $** |
| **Total J1** | 42 à 51 h | **96 à 115 $** |

10. **b3f coûte presque autant que a0q et b0s réunis.** Une époque de b3f dure 238 s chronométrées (b0s : 137 s) : son
    encodeur lit 3 images. Il fait 49 % du temps d'entraînement de J1.
11. **Le CEM de référence de LeHami fait les deux tiers de l'évaluation** (67 %) : 300 candidats × 30 itérations à
    chaque décision, quand nos trois planificateurs gelés en ont 10 fois moins. Sans lui, l'évaluation tomberait à
    environ 6,7 h.
12. **L'évaluation de J1 devra découper ses lots.** Un déroulé de 800 lignes sur 81 images avec rétropropagation (le GD
    au budget 4) ne tient pas dans les 44 Go de la carte pour LeWM (b0s et b3f) ; le temps, lui, ne change presque pas.
13. **J2, estimation** : 62 entraînements au prix de b0s, 87 h, et une évaluation de 13,5 h, soit environ **229 $** sur
    Modal (optimiste : les tailles × 2 et × 4 comptées au prix de la taille × 1 ; lecture la plus large du protocole
    pour l'évaluation).
14. **Sur une RTX 4090 de RunPod** (0,34 $/h, prévue au protocole pour la masse), J1 coûterait environ **14 à 17 $** si
    la carte allait aussi vite qu'une L40S. Cette vitesse n'est **pas mesurée** : c'est l'hypothèse du protocole, que
    J0 a déjà montrée trop optimiste une fois (36 % d'écart sur a0q).

### Plusieurs entraînements par carte (17/11, 15 h 41, règle écrite avant)

| Entraînements de b3f à la fois | Vitesse totale (pas/s) | Facteur f | GPU occupé | Mémoire GPU |
| --- | --- | --- | --- | --- |
| 1 | 10,1 | 1,00 | 31 % | 1,7 Go |
| 2 | 18,9 | 1,87 | 85 % | 3,5 Go |
| **4 (retenu)** | **26,4** | **2,61** | 89 % | 7,0 Go |
| 6 | 25,2 | 2,50 | 94 % | 10,4 Go |

20. **Une L40S mène 4 entraînements à la fois, et fait 2,6 fois plus de travail par heure.** Au-delà, rien ne se gagne
    (6 à la fois : 2,5). La mémoire n'a jamais été la limite (10 Go sur 45 à 6 à la fois).
21. **Les entraînements de J0 manquaient de processeur.** Seul sur 16 cœurs, b3f fait 10,1 pas/s, contre environ 6 sur
    les 4 cœurs de J0. Non compté dans le devis (la règle ne retient que f).
22. **Devis de J1 refait (entraînements ÷ 2,61, évaluation inchangée)** : Modal 67 à 82 $ ; RunPod L40S 21 à 26 $ ;
    RTX 4090 de RunPod 9 à 11 $ si elle va aussi vite (non mesuré). L'évaluation pèse maintenant plus que les
    entraînements, et son rangement à plusieurs par carte n'est pas mesuré. Sur RunPod, il faut un pod d'au moins 16
    cœurs pour retrouver ce facteur.

### Les cartes de RunPod (17/11, soir)

Même banc sur une RTX 3090 de RunPod Community (16 cœurs, 62 Go, 0,22 $/h, pilote CUDA ≥ 13), règle écrite avant
(`JOURNAL.md`, 17/11, 19 h 29 et 20 h 08) :

| Carte (prix/h) | 1 à la fois | 2 | 4 | GPU occupé à 4 | Coût par million de pas (à 4) |
|---|---|---|---|---|---|
| RTX 3090 RunPod (0,22 $) | 8,5 pas/s | 15,0 | **20,4** | 94 % | **3,0 $** |
| L40S RunPod (0,79 $) | 10,1 | 18,9 | **26,4** | 89 % | 8,3 $ |
| L40S Modal, 16 cœurs (2,96 $) | 10,1 | 18,9 | 26,4 | 89 % | 31 $ |

(La L40S a été mesurée sur Modal ; sur RunPod c'est la même carte, au prix de RunPod.)

23. **La 3090 est environ 25 % plus lente que la L40S, mais 3,6 fois moins chère par pas.** Elle mène aussi 4
    entraînements à la fois (6,2 Go sur 24 ; carte saturée, 94 %).
24. **Devis de J1 sur 3090** : entraînements ≈ 2,7 $ (12,4 h de carte, mesuré) ; évaluation 4,9 à 12,6 $ (non mesurée :
    entre le ralentissement des entraînements et celui des puissances de calcul brutes, hypothèse ; ses lots de GD à
    découper pour 24 Go) ; **total ≈ 8 à 16 $**.
25. **L'installation de l'environnement prend environ 46 min dans un pod** (torch 2.15 et CUDA 13 téléchargés), à
    payer une fois par pod ; et un hôte RunPod peut ne jamais démarrer (une 4090 bloquée 33 min, supprimée, facturée
    0,04 $). Il faut un pilote CUDA ≥ 13 (filtre du lanceur). 4090 et 5090 : non mesurées (aucun hôte utilisable).
    Dépense RunPod du 17/11 : 0,24 $ par pod (solde affiché 9,62 $, écart non expliqué).

## La porte de J0

- **Condition 1 (tables retrouvées)** : remplie le 16/11 (12 cases décisives sur 12).
- **Condition 2 (devis sous le plafond)** : **pas remplie telle que le protocole l'a chiffrée.** Sur Modal, J1 coûte 96
  à 115 $, pour environ 18,8 $ de crédits restants ce mois (30 $, dont environ 11,2 $ dépensés, estimation) et un
  plafond de 20 $ de location. L'ordre de sacrifice du protocole ne suffit pas : ses premiers sacrifices portent sur
  J2 et J3, et J1 protège le jumeau, l'oracle et les 5 graines. Elle ne pourrait l'être que par un choix de Captain
  (questions ci-dessous). **La porte de J0 reste donc ouverte.**
  **Mise à jour du 17/11 au soir (constats 23 à 25)** : sur une 3090 de RunPod, J1 coûte environ 8 à 16 $, sous le
  plafond de 20 $ de location. **La condition 2 est remplie si l'on accepte l'estimation de l'évaluation**, qui n'est pas
  encore mesurée sur cette carte. Fermer la porte est la décision de Captain.

## Questions à Captain, avec une recommandation pour chacune

1. **Où faire tourner J1 ?** (a) Sur une RTX 4090 de RunPod, après un court chronométrage (une époque de b0s et les
   primitives, < 0,5 $ ; il faut un compte RunPod à ton nom) ; (b) sur Modal, étalé sur plusieurs mois de crédits ;
   (c) sur Modal en réduisant J1 : le CEM de référence de LeHami en moins (≈ −24 $), b3f à 3 graines au lieu de 5
   (≈ −11 $ d'entraînement) ; il resterait environ 61 à 77 $, encore au-dessus du plafond. **Recommandation : (a)**, parce que c'est la seule qui garde
   J1 entier sous le plafond, à condition que le chronométrage le confirme ; (c) en repli.
2. **La sonde de LeHami** (constat 6) : **fait le 17/11** sur ta demande (constats 15 à 17).
3. **Le seuil de vitesse au pixel près** (constat 3) : mesurer sur le jeu de J1 si une vitesse de 0,5 rad/s se voit
   dans les images, avant l'évaluation, sans changer le seuil. **Recommandation : oui**, sur le Mac.
4. **Allonger le déroulé supervisé** (constat 9) : **recommandation : non pour l'instant**, à revoir avec la sonde
   refaite.

**Fermeture des points ouverts (réponses de Captain, 17/11, 14 h 10).** Constat 3 : fermé par le constat 18. Constat 9
(déroulé 8 → 16/32) : non pour J1, noté « à évaluer ». Constats 16, 17 et 19 : écrits au plan d'analyse de J1
(`JOURNAL.md`, 17/11). Restent ouverts : **la machine de J1** (dossier « least-action-wm · Où faire tourner J1 », essais proposés) et
**la porte de J0**, qui en dépend.

**Mise à jour du 17/11 au soir.** La machine de J1 : **une RTX 3090 de RunPod Community** (16 cœurs, pilote CUDA ≥ 13),
4 entraînements par carte (constats 23 à 25). Recommandation pour la porte : la fermer, et mesurer l'évaluation sur 3090
au début de J1, avant de la lancer en entier.

**Les deux chiffres.** 25 constats dans ce rapport ; 1 point reste ouvert : la porte de J0 (décision de Captain).
