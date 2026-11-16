# Journal du protocole

Chaque modification du protocole (et chaque valeur gelée) est datée ici. Le protocole de référence est
« SLD : protocole » du 15/11/2026 (copie : `PhD_World_Models_JEPA/sld/PROTOCOLE_SLD_2026-11-15.md`).

## 2026-11-15 — mise en place (tâches 1 et 2)

- Dépôt créé par `setup_project.py`, Python 3.12, dépendances déclarées dans `pyproject.toml` et verrouillées
  par `uv.lock` (LeHami et stable-worldmodel en chemins locaux éditables sous `third_party/`).
- Commits épinglés : LeHami `f76f65f`, stable-worldmodel `21446f1`, le-wm `8edfeb3`.
- Correctif Mac `patches/lehami_mps.diff` (repris de `sld/lot_x`) et son test `tests/test_mps_patch.py`.
- `.gitignore` : `models/` et `data/` ancrés à la racine (`/models/`, `/data/`), sinon les sous-paquets
  `least_action_wm.models` et `least_action_wm.data` seraient ignorés.
- Aucun changement au protocole.

## 2026-11-15 — page de présentation déplacée

- `sld.html` et ses figures `sld-*.js` passent de `PhD_World_Models_JEPA/pages_projet/` à `docs/` ; `commun.css`,
  KaTeX, d3 et `preparer_artifact.py` y sont COPIÉS (la page CTE garde les originaux). Republier : voir `docs/README.md`.

## 2026-11-15 — tâche 3 : pendule avec frottement et jeu « pendule faible »

- Frottement visqueux : θ'' = −(g/L) sin θ + u/(mL²) − γ θ', γ en s⁻¹ (même convention que `sld/theorie/verif_gramien.py`,
  où la vitesse décroît en exp(−γΔt)). Oracle PyTorch dérivable : même RK4, mêmes 8 sous-pas par image.
- **Écart au protocole (test de l'empreinte).** Le script de LeHami lui-même, lancé dans notre venv (h5py et HDF5 2.0 actuels),
  écrit un fichier stable d'une fois à l'autre mais d'empreinte `20616c1e…`, pas la `9ae8f830…` notée dans son fichier de
  découpage : la différence vient des bibliothèques d'écriture, pas de la physique. Le test devient : à γ = 0 et avec les
  réglages de LeHami, notre générateur écrit un fichier identique octet pour octet à celui du script de LeHami dans le même
  environnement (`tests/test_pendulum.py`, test lent). L'empreinte d'origine reste un trou : on ne peut pas la vérifier sans
  le fichier publié ou les versions de bibliothèques de LeHami.
- Jeu « pendule faible » (seed 0, 1 kg, 1 m, ±12 N·m tenu 3 images, rejet au-dessus de 7,83 rad/s) : 900 épisodes, 72 000
  images, 18,8 s. Rejet : 3 860 tirages sur 4 760 (81 %, le protocole attendait environ 80 %). 14,8 % des images ont plus
  d'énergie que le sommet. Rendu : règle de LeHami (tige à l'échelle de la plus longue), donc tige de 25 px ici contre 17,9 px
  pour la même longueur dans le jeu de LeHami (choix non fixé par le protocole, signalé).

## 2026-11-15 — tâche 4 : optimum CasADi + IPOPT (valeurs gelées)

- `optimum/casadi_pendulum.py` : effort minimal Σ u² Δt sur la vraie physique (même RK4, mêmes 8 sous-pas que
  `envs/pendulum.py`, frottement compris), couples par blocs de 3 images, bornes ±u_max, arrivée dans la boîte du succès
  (|θ − π| ≤ 0,1 rad, |ω| ≤ 0,5 rad/s) à l'image N, meilleur de 5 départs d'IPOPT. Le plan optimal arrive sur le bord de
  la boîte (θ = π − 0,1, souvent ω = 0,5) : rejoué sur le simulateur NumPy, il y reste à 10⁻⁵ près.
- **Départ d'IPOPT corrigé.** Les anciens scripts partaient d'une droite θ = 0 → π, qui viole la dynamique : IPOPT restait
  dans de mauvais optimums locaux (à 42 images, 14 départs sur 32 convergent, tous à 25,58 ; à 51 images, 25,62 au lieu de
  19,35). On part maintenant d'une onde carrée de couples ET des états qu'elle produit vraiment : 32 départs sur 32
  convergent et trouvent mieux. Balayage reproductible : `scripts/optimum_starts.py`.
- **5 départs retenus** (demi-ondes, signe) : (1, +), (2, +), (3, +), (4, −), (6, +). Sur 32 départs, ils retrouvent le
  meilleur effort à 30, 33, 42, 51 et 81 images.
- **Valeurs gelées** (1 kg, 1 m, 4 N·m, γ = 0, départ en bas au repos) : effort minimal 45,69 à 30 images ; 29,98 à 33 ;
  **23,885 à 42 (référence du test)** ; 19,35 à 51 ; 11,27 à 81. En N² m² s.
- **Écart au protocole (test « Optimum »).** Le protocole attendait « aucune solution en 30 images ». C'est faux avec la
  boîte d'arrivée : la levée est faisable dès 30 images (45,69), et aucune solution n'existe à 29 images ni en dessous
  (32 départs, blocs de 3 ou couple par image). L'ancien seuil de 32 images venait de l'arrivée exacte (θ = π, ω = 0) :
  vérifié, avec les blocs et l'arrivée exacte, rien à 30 et 31, solution à 32 (44,31). Le test devient : rien à 29 images,
  référence 23,885 à 42 images. Les horizons du protocole ne changent pas (42 et 81 restent faisables, 9 et 21 non).
  La page du projet passe de « 32 images » à « 30 images ».
- « Aucune solution » veut dire : aucun des départs n'a convergé, pas une preuve d'infaisabilité.

## 2026-11-15 — tâche 5 : coût, gradient borné, levée du vrai pendule par l'oracle

- `planning/cost.py` : le coût J(u) du protocole (écart final normalisé par max(σ, σ_min), effort (λ/N) Σ (u_b/mgL)²),
  couples par blocs de 3 images (`expand_blocks`). Le terme LeWM en différences de latents viendra avec les adaptateurs (tâche 7).
- `planning/gd.py` : Adam sur les couples par bloc, projection dans [−u_max, u_max] après chaque pas, 8 départs, meilleur gardé.
- `metrics/success.py` : boîte du but avec l'angle **ramené dans [−π, π]**, comme LeHami (`plan_pendulum_swingup.py`,
  |wrap(θ − θ_goal)|) : θ = −π + 0,02 est en haut. Sans ce repli, un plan réussi était compté comme un échec.
- **Réglages provisoires (pas gelés, ils se règlent à la tâche 6)** : pas d'Adam 0,4 N·m (celui de la figure de la page),
  100 itérations. Choix techniques par la norme ou un précédent : au premier coup, le « plan précédent » est le plan nul
  (précédent : la figure de la page, départ 1 = plan nul) ; le plan décalé de 6 images (2 blocs) est complété par des
  couples nuls à la fin (convention de pytorch-mppi, `u_init = 0`).
- **Levée par l'oracle** (latent = (sin θ, cos θ, ω/ω₀), σ = 1, λ = 0,1, départ en bas au repos, plan joué d'un coup, seed 0) :
  rien à 21 images (attendu, aucun plan sous 30) ; levé à 42 images (effort 32,0, soit 1,34 fois l'optimum 23,9), à 51 images
  (34,0, 1,76 fois l'optimum 19,35) et à 81 images (42,7, 3,8 fois l'optimum 11,27). Le gradient lève donc le vrai pendule
  avec un coût au but final : le risque n° 1 du plan ne se réalise pas sur la vraie physique. L'effort reste loin de
  l'optimum, surtout aux longs horizons : avec un coût qui ne regarde que la fin, rien ne pousse le plan vers l'effort minimal
  au-delà du terme λ. Avec 300 itérations à 51 images, le plan finit en θ = −3,12 (en haut, de l'autre côté).
- Tests : coût nul au but seulement, insensible à l'échelle d'une dimension (et sensible sans σ), bornes jamais dépassées
  (et l'optimum libre est hors des bornes), gradient = différences finies à 10⁻⁸ près (gradient coupé : 17 %), solution fermée
  du système linéaire régularisé retrouvée (λ = 0,1, distinguée de λ = 0,5) ; test lent : levée à 51 images, échec à 21.

## 2026-11-16 — tâche 6 : règles écrites AVANT tout calcul de boucle fermée

Écrites le 16/11 à 00:00 (heure de Captain), avant le premier épisode en boucle fermée. Tout ce qui suit se juge sur l'oracle
(latent = (sin θ, cos θ, ω/ω₀), σ = 1), jamais sur un modèle appris.

- **Épisode** (protocole, J1) : 20 départs fixes (le 1ᵉʳ en bas au repos, 19 tirés avec la graine 1234, θ₀ ∈ ±0,3 rad,
  ω₀ ∈ ±0,5 rad/s), 5 images de mouvement libre (couple nul), puis 150 images. Un plan toutes les 6 images (2 blocs joués),
  couple borné à 4 N·m, plan suivant = plan précédent décalé de 2 blocs. Exécution sur le simulateur NumPy. Graine du
  planificateur 0, graine du bruit 1, séparées. Les 20 épisodes d'une condition sont planifiés ensemble (un seul lot) :
  chaque épisode garde ses propres départs et son meilleur départ, le résultat est le même qu'un par un, en plus rapide.
- **Oracle bruité** : à chaque décision, l'oracle voit θ + ε, ε ~ N(0, s²), s = 0,011 puis 0,068 rad (erreur d'angle de la
  sonde de LeHami) ; la vitesse est vue exacte (le protocole ne donne qu'une erreur d'angle).
- **Trois formes du coût dans le temps** : « fixe » (but à H images de chaque décision, celle de LeHami) ; « échéance »
  (but à l'image H comptée depuis la 1ʳᵉ décision ; l'horizon raccourcit, arrondi au multiple de 3 supérieur, jamais sous
  6 images) ; « fin » (écart au but moyenné sur les K = min(10, H) dernières images de l'horizon, 10 images = « tenu »).
- **Règle 1, réglage du gradient** (forme « fixe », λ = 0,1, sans bruit) : grille Adam pas ∈ {0,1 ; 0,2 ; 0,4 ; 0,8} ×
  itérations (1ʳᵉ décision / suivantes) ∈ {(50, 15) ; (100, 30) ; (200, 60)}, plus L-BFGS (pas 1, (100, 30)). On garde le
  réglage qui a le plus d'épisodes « tenu », sommés sur les 4 horizons (80 épisodes). Égalité : le moins d'itérations,
  puis le pas le plus petit.
- **Règle 2, forme du coût** (réglage de la règle 1, λ = 0,1, sans bruit) : la forme qui a le plus d'épisodes « tenu »
  sur les 4 horizons ; égalité : le plus de « levé » ; encore égalité : « fixe » (le défaut du protocole).
- **Règle 3, niveau de succès du chiffre de tête** (réglage et forme retenus, λ = 0,1) : « tenu » est atteignable si
  l'oracle bruité à 0,068 rad tient au moins 5 épisodes sur 20 (le seuil de la porte de J1) à au moins un horizon. Alors le
  chiffre de tête est « tenu ». Sinon, la question revient à Captain (protocole, portes précisées).
- **Mesures de la tâche 6** (celles qui n'ont pas besoin d'un modèle) : levé, tenu, temps d'arrivée, part de l'énergie du
  sommet, effort réel, signature du pompage, mode d'échec, planchers (couple nul, couples au hasard). L'écart à l'optimum
  et le détour sont calculés sur la condition retenue (sans bruit, λ = 0,1 et λ = 0) : optimum de CasADi au même départ
  (après les 5 images libres) et au même temps d'arrivée. Gramien, fidélité des sensibilités, contraction : tâche 7.
- **Amendement, avant la grille (16/11, 00:40)** : en mettant au point la boucle, un seul départ (en bas au repos, H = 42,
  réglages provisoires) a été joué avec les 3 formes : « fixe » et « fin » ne lèvent pas (13 et 15 % de l'énergie du
  sommet), « échéance » lève à 4,3 s et tient. Régler le planificateur sur « fixe » le réglerait sur une forme qui échoue,
  et la règle 1 choisirait alors par l'égalité (le moins d'itérations). L'ordre est donc inversé : **règle 2 d'abord** (forme
  choisie avec les réglages provisoires, pas 0,4 et (100, 30)), **puis règle 1 sur la forme retenue**. Les règles elles-mêmes
  ne changent pas. Ce départ unique est un essai de mise au point, pas un résultat : il est refait dans la grille.

## 2026-11-16 — tâche 6 : résultats et valeurs gelées

Script `scripts/task6_oracle.py`, tableau complet dans `reports/task6_oracle.md`, épisodes bruts dans `runs/task6/` (ignoré).
72 conditions de 20 épisodes, environ 35 min sur le Mac (6 processus). Règles appliquées telles qu'écrites plus haut.

- **Règle 2, forme du coût : « échéance » retenue** (tenu 55/80, contre 20 pour « fixe » et 21 pour « fin »). Par horizon,
  « fixe » tient 20/20 à H = 9 et 0/20 à 21, 42 et 81 ; « fin » tient 20/20 à H = 9 seulement ; « échéance » tient 0, 15,
  20, 20. Un horizon fixe court (0,9 s) lève donc le pendule en boucle fermée, à un effort plus élevé (45 contre 30 à 42 pour
  l'échéance) : l'échec de l'horizon fixe dépend de l'horizon, il n'est pas général. « Échéance » échoue à H = 9 parce
  qu'après l'échéance l'horizon reste à 6 images.
- **Règle 1, planificateur : Adam, pas 0,2, itérations (50, 15)** (tenu 58/80). Les 12 réglages d'Adam tiennent entre
  53 et 58 sur 80 : le choix est faiblement déterminé, l'écart tient dans quelques épisodes. L-BFGS (une mémoire commune à
  tous les départs, raccourci noté dans `planning/gd.py`) ne tient rien (0/80, levé 21/80) : écarté.
- **Règle 3, niveau du chiffre de tête : « tenu »**, mais de justesse. Avec l'oracle bruité à 0,068 rad, tenu 0, 5, 4 et
  2 sur 20 aux horizons 9, 21, 42 et 81 : le seuil de 5 n'est atteint qu'à H = 21. À 0,011 rad : 0, 16, 20, 20 (comme sans
  bruit). Même un modèle parfait qui lit l'angle aussi mal que LeHami passerait à peine la porte de J1.
- **λ = 0** : tenu 0, 17, 20, 20, effort proche de λ = 0,1 (le terme d'effort pèse peu ici).
- **Écart à l'optimum** (sans bruit, même départ, même temps d'arrivée) : médiane 4,9 fois l'optimum à H = 21, 1,6 à 42,
  4,8 à 81 (λ = 0 : 4,1 ; 1,7 ; 5,3). Détour médian : −2, 0 et 1 demi-oscillation.
- **Planchers** : couple nul et couples au hasard ne lèvent jamais (0/20) ; le hasard atteint en moyenne 87 % de l'énergie
  du sommet.
- **Valeurs gelées avant tout modèle appris** : forme « échéance », Adam pas 0,2, (50, 15) itérations, 8 départs, niveau
  « tenu » ; niveaux de budget ¼, 1, 4 (inchangés) ; seuil de R² 0,5 (inchangé). **Pas gelées** : le plancher de σ (le
  protocole ne donne aucune valeur de départ : trou signalé, à fixer à la tâche 7 quand σ est mesuré sur un modèle) et la
  répartition du CEM (tâche 8, même procédure que la règle 1).
