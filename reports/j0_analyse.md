# J0 : analyse des résultats (17/11)

Sources : `reports/j0_gate.md` (porte), `runs/j0_eval/` (nos sorties : sondes, 600 épisodes de planification, journal),
`runs/j0_logs/` (entraînements), les données brutes du papier (`third_party/LeHami/paper_figures/data/actuated_pendulum`,
3 graines par modèle). Scripts, relançables sur le Mac en quelques secondes : `reports/j0_analyse/table1.py`,
`table2.py`, `deroule.py` (données du papier seulement), `courbes.py`, `donnees_page.py` (données des figures de la page).
Relecture indépendante (Codex, fichiers seuls) : `reports/j0_analyse/codex/relecture.txt`, 12 constats, tous repris ici.

**Les deux chiffres.** Constats : 17. Encore ouverts : 4 (points 9, 10, 12 et 13) ; le point 8 est mesuré depuis (point
17), les défauts de l'outil (point 11) sont corrigés, le reste est établi.

**Statut de la porte.** Condition de reproduction (tables 1 et 2) : satisfaite. Condition du devis sous le plafond :
pas encore faite. La porte de J0 reste donc ouverte tant que le devis n'est pas refait (protocole, « Ordre des
expériences et portes »).

## Ce que J0 dit

1. **On reproduit les chiffres de LeHami.** Les 12 cases décisives sont dans la fenêtre imprimée du papier (moyenne
   ± 2 écarts types). Sur les mêmes 50 épisodes de test, nos succès épisode par épisode suivent ceux de chaque graine
   du papier (corrélation moyenne 0,56) au moins autant que ses graines se suivent entre elles (0,47) ; 6 cases × 3
   paires, `table2_detail.json`. C'est compatible avec la variabilité d'une graine à l'autre, sans le démontrer : une
   part de cet accord vient simplement de ce que certains épisodes sont faciles pour tous.
2. **Le fait central de LeHami est retrouvé.** Depuis son état latent, LeHami lit la vitesse (correction du 2/12 : « d'une seule image » était faux, son impulsion est
   calculée sur quatre images par un filtre de Savitzky-Golay fixe ; R²(ω) de la
   sonde MLP 0,988 ; papier 0,987), LeWM b0s ne la lit pas (−0,011 ; papier −0,011). LeWM reconstitue la vitesse à
   partir de ses trois derniers latents : après un pas du prédicteur, une sonde MLP réajustée la lit à 0,990. Mais le
   but de la table 2 est encodé à partir d'une seule image, sans vitesse. Au critère « vitesse au but », LeWM réussit 16 %
   des épisodes (R = 15), moins que le couple nul (24 %, chiffre du papier) ; le papier a le même constat (18,4 %).
3. **Les deux cases rapportées ratées ne disent rien de physique.** MAE θ du 25-NN de LeWM : nous 1,087, les trois graines
   du papier 1,086, 1,086 et 1,088 (10⁻² rad) ; la fenêtre imprimée « 1,1 ± 0,0 » est un effet d'arrondi. MAE ω de la
   ridge de LeHami : 1,173 contre 1,167 à 1,169, soit 0,4 % de plus.
4. **Temps et coût mesurés.** Époque sur L40S : a0q 120 s (le chronométrage d'une époque disait 88 s, +36 %), b0s 145 s
   (137 s). Entraînements ≈ 6 $, porte ≈ 2,3 $ (estimés depuis les durées, pas depuis la facture Modal).

## Ce que J0 ne dit pas (ou pas encore)

5. **Sur les graines brutes du papier, une case décisive sort.** La porte compare aux valeurs imprimées (règle écrite
   avant le calcul). Avec les valeurs brutes des 3 graines et l'écart type d'échantillon (celui de la table 1 imprimée),
   le R²(ω) du 25-NN de LeWM vaut −0,1043 contre −0,1028 ± 0,0005 (2,8 écarts types) ; la ridge de LeHami est à −1,6.
   Soit 11/12 (10/12 avec l'écart type de population). La conclusion physique ne change pas, mais avec 3 graines
   l'écart type lui-même est mal connu, et une fenêtre de 0,001 sur un R² nul pèse peu.
6. **Une seule graine.** Notre LeHami planifie un peu mieux que le papier : au-dessus de la moyenne du papier dans les 6
   cases de planification mesurées (R = 9 et 6, trois critères), au-dessus des trois graines du papier dans 5. Ces cases
   viennent du même modèle et ne sont pas indépendantes. Cause inconnue : chance, choix du meilleur point par l'erreur de
   validation, jeu régénéré non identique octet pour octet. Rien à corriger, mais J1 ne doit pas s'appuyer sur ce surplus.
7. **J0 ne teste rien de least-action-wm.** La table 2 n'est pas une levée depuis le bas : départs et buts sont pris dans des
   trajectoires enregistrées du jeu de LeHami (masses et longueurs variées), le but 30 images plus loin, avec le CEM de
   LeHami et sans effort. Le pendule faible, le levé depuis le repos, le gradient, GRASP, les horizons 42 et 81, l'effort :
   tout cela commence en J1.
8. **Le premier risque n'est pas mesuré sur nos modèles.** Le protocole demandait en J0 l'erreur de la sonde et le R²
   de la position latente le long du déroulé (10, 20, 40, 80 pas ; un horizon est informatif si ce R² dépasse 0,5). Les
   mesures du déroulé de nos vrais points ont été calculées sur Modal, puis perdues : l'évaluation de LeHami les écrit
   dans son dossier `results/`, qui ne sortait pas du conteneur. Les fichiers locaux du même nom venaient de l'essai de
   fumée du 16/11 à 14 h 41 (`summary.json` pointe sur `runs/j0_smoke/`) ; ils sont rangés dans
   `runs/j0_smoke/lehami_results_fumee/`. Le jeu de LeHami a des épisodes de 80 images : son déroulé s'arrête à 76 pas.
   **Ce que disent déjà les données du papier** (déroulé en boucle ouverte lu par une sonde 25-NN ajustée sur
   l'encodeur, partie test, 3 graines ; `deroule.py`) : erreur d'angle de LeHami 0,10 rad à 0 pas (l'erreur de la
   sonde seule), 0,32 à 10, 0,46 à 20, 0,60 à 30, 0,71 à 40, 0,84 à 75 ; LeWM 0,01, 0,11, 0,30, 0,42, 0,60, 0,93. Le
   R²(ω) de LeHami passe de 0,84 à 0,41 (10 pas), 0,33 (30 pas), puis sous 0 dès 40 pas. Ces chiffres mêlent l'erreur de
   la sonde et celle du déroulé. Ils disent que la lecture se dégrade nettement avant 30 pas, l'horizon minimal du levé
   en J1 : le risque est plausible. La table 2 réussit malgré cela, en replanifiant toutes les 6 à 15 images ; que la
   replanification en soit la cause n'est pas démontré.
9. **Pas mesurés non plus** : l'erreur à un pas selon la vitesse et l'angle (rivale « géométrie ») ; le gramien et la
   fidélité des sensibilités des vrais modèles (ces instruments n'ont tourné que sur des modèles de fumée) ; le contrôle
   écrit d'avance des coordonnées plafonnées du coût (plus de 25 % plafonnées dans un bloc sur un modèle de J0 : la
   règle revient au journal, JOURNAL.md, tâche 7) et le poids de la vitesse dans le coût de LeWM.
10. **La porte a deux conditions** : les tables (faites) et le devis sous le plafond de Captain (pas encore refait).

## Défauts de l'outil, corrigés le 17/11

11. `run/evaluate_j0.py` garde maintenant les sorties de LeHami de chaque modèle dès qu'elles existent, même si une étape
    suivante échoue (`keep_results`, dans `j0_eval/results/`, sans mélanger avec une copie plus ancienne), et vide
    `results/<exp>` avant d'évaluer, en échouant si quelque chose reste (`fresh_results`) : `run_eval.py` reprend une
    sonde en cache dont il ne vérifie que la taille d'entrée, donc une sonde de fumée aurait été relue sans bruit sur de
    vrais points. Sur Modal, l'image exclut `results/` et le journal montre des sondes entraînées : la porte de J0 n'est
    pas touchée. Deux tests, chacun avec sa version cassée qui échoue ; celui de la chaîne complète simule une coupure
    pendant la planification (`tests/test_evaluate_j0.py`). Suite complète : 104 tests passent.

## Ce que cela implique pour J1

12. **Avant J1 : refaire les mesures manquantes de J0 sur les vrais points** (lecture seule, aucun entraînement) : ~~déroulé
    jusqu'à 76 pas avec le R² de la position latente~~ (fait, point 17), erreur à un pas selon la vitesse et l'angle, coordonnées plafonnées,
    poids de la vitesse de LeWM. Sur le processeur du Mac (gratuit, long : la table 1 de LeHami prend ~40 min sur L4) ou
    ≈ 1 $ sur L40S (estimé). Choix de Captain.
13. **Le devis de J1 sera plus lourd que l'estimation du protocole** (0,8 h par entraînement) : mesuré 1,2 h (a0q) et
    1,4 h (b0s), soit ≈ 2,7 $ et 3,3 $ sur L40S. Les 10 entraînements a0q et b0s de J1 font déjà ≈ 30 $, avant b3f
    (pas chronométré, encodeur à 3 images) et avant l'évaluation de J1 ; le protocole demande aussi de chiffrer
    l'évaluation de J2. À comparer aux crédits Modal restants du mois (30 $, dont ≈ 10 $ dépensés le 16/11) et au plafond
    de location (20 $, 50 $ si prometteur). Le journal détaillé et le garde-fou intégré au lanceur, demandés le 16/11,
    passent aussi avant tout entraînement.
14. **Pas de raccourci évident sur les époques** (à évaluer, pas adopté) : l'erreur de validation de LeHami est à 5 % de
    son meilleur dès l'époque 7, mais celle de LeWM baisse encore à l'époque 35 (0,155 → 0,016, meilleure à la dernière).
    Couper les époques désavantagerait le jumeau.
15. **Lire J1 comme le protocole le prévoit**, pas par fenêtres d'écarts types : valeurs de chaque graine et intervalle
    de Student à 95 % sur les différences appariées entre bras, sur 5 graines (l'effectif réel ; les 20 départs se
    ressemblent). La porte de J0 était le seul endroit à fenêtres.
16. **LeWM n'est pas aveugle à la vitesse en J1** : son coût y porte sur (z, z − z précédent), le but étant un clip de 3
    images. Un échec de LeWM au niveau « tenu » ne s'attribuera à la vitesse qu'après avoir vérifié que ce coût la voit
    (poids de la vitesse, point 12). b3f reste rapporté à côté de chaque chiffre.

## Ajout du 17/11, 1 h 50 : le déroulé remesuré sur L40S (accord de Captain, ≈ 1 $)

17. **Le premier risque, mesuré sur nos vrais points** (`scripts/modal_train.py --rollout`, `run_eval.py` seul, même
    carte L40S ; ≈ 24 min de bout en bout, moins de 1 $ ; sorties dans `runs/j0_rollout/results/`, toutes revenues sauf
    les trois fichiers de `dump_probe_fit_scatter.py`, volontairement pas relancé ; sondes entraînées à neuf ; Volume
    supprimé, aucune app). `deroule.py` :
    - Notre déroulé redonne celui du papier : erreur d'angle du 25-NN 0,29 / 0,56 / 0,68 / 0,83 rad à 10 / 30 / 40 /
      76 pas pour LeHami (papier 0,32 / 0,60 / 0,71 / 0,89), 0,10 / 0,40 / 0,48 / 0,87 pour LeWM (0,11 / 0,42 / 0,60 /
      0,97) ; un peu en dessous du papier aux longs horizons.
    - Règle du protocole (horizon informatif si le R² de la position latente dépasse 0,5) : LeHami informatif jusqu'à
      76 pas (R² de q 0,92 à 21, 0,88 à 42, 0,73 à 76) ; LeWM jusqu'à 65 pas (0,83 à 21, 0,67 à 42, sous 0,5 dès 66).
    - **L'impulsion latente de LeHami se perd vite** : R² de p sous 0,5 dès 8 pas (la longueur du déroulé supervisé),
      négatif avant 20 pas, −5,2 à 76. La sonde le confirme : R²(ω) du 25-NN 0,44 à 10 pas, 0,46 à 30, ≈ 0 à 40.
    - Pour J1 : la rivale « précision longue » est vivante (à 42 pas, position de LeHami plus fidèle que celle de LeWM,
      0,88 contre 0,67) ; d'où l'importance de lire chaque chiffre du gradient à côté du CEM. L'horizon de 81 images de J1
      dépasse ce que ce jeu permet de mesurer (76 pas) ; la même mesure sur le pendule faible se fera en J1.
