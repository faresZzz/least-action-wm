# Journal du protocole

> Note (2026-12-02): this project was called « SLD » (cycle 2) internally until 27/11/2026. It is now least-action-wm, and is distinct from structured-latent-dynamics. Older entries below keep the old name.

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

- `index.html` et ses figures `lawm-*.js` passent de `PhD_World_Models_JEPA/pages_projet/` à `docs/` ; `commun.css`,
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

## 2026-11-16 — tâche 7 : règles écrites AVANT toute mesure sur un modèle

Écrites avant d'avoir encodé une seule image avec un modèle, même de fumée. Les modèles de fumée (200 pas, graine 0,
jeu « pendule faible ») servent à vérifier le code ; aucun de leurs chiffres n'est un résultat ni ne fige une valeur.

- **Plancher σ_min (trou de la tâche 6, fermé ici par une règle).** σ_i est l'écart type de la coordonnée i des
  grandeurs du coût, mesuré une fois par modèle sur 2 000 instants tirés des épisodes d'entraînement (graine 0), chacun avec les images qui le précèdent autant que le modèle en demande.
  **σ_min = 0,1 × médiane des σ_i du modèle**, toutes coordonnées du coût confondues. Raison : une coordonnée qui varie
  dix fois moins que la coordonnée typique porte surtout du bruit, et sans plancher son poids 1/σ² dans J croît sans
  limite ; le plancher est relatif, et non absolu, parce que les échelles des latents diffèrent d'un modèle à l'autre
  (c'est la raison d'être de la normalisation). C'est la règle, donc la formule, qui est fixée ; le nombre se calcule à
  chaque chargement d'un modèle. **Contrôle écrit d'avance** : on rapporte la part des coordonnées plafonnées, par bloc
  (q et p pour LeHami, z et Δz pour LeWM). Si plus de 25 % des coordonnées d'un bloc sont plafonnées sur un modèle
  entraîné (J0), la règle revient ici, datée, avant toute évaluation ; elle ne change pas en silence.
- **Grandeurs du coût de chaque modèle.** LeHami : (q_H, p_H), le but étant l'ancre de 4 images du pendule immobile en
  haut (p du but vient du gabarit de LeHami, nul sur une image fixe). LeWM (b0s, b3f) : (z_H, z_H − z_{H−1}), le but
  étant le clip de 3 images immobiles en haut. Le protocole dit « les différences entre latents voisins » ; on n'en
  garde qu'une, la plus récente, pour que la moitié des coordonnées porte la position et l'autre la vitesse, comme q et p
  chez LeHami. Poids de la vitesse : 1 après normalisation par σ (le protocole le mesure en J0).
- **Sonde non linéaire** (gramien et fidélité) : un MLP (2 couches cachées de 128, tanh) de l'état complet (q, p pour
  LeHami ; les 3 latents du contexte pour LeWM) vers (sin θ, cos θ, ω/ω₀), angle lu par atan2. Entraînée sur 80 % des
  2 000 instants, erreur rapportée sur les 20 % restants (angle en rad, ω en rad/s).
- **Gramien physique** : J_k = ∂(θ_H, ω_H/ω₀)/∂u_k pour chaque bloc k de 3 images, W_H = Σ_k J_k J_kᵀ (2 × 2). Oracle :
  même calcul sur la vraie physique, sans sonde. On rapporte λ_min, λ_max et la trace de W_H, et leur rapport à l'oracle.
- **Fidélité des sensibilités** : pour chaque âge a = N − 1 − k du bloc, cosinus entre J_k du modèle et J_k de l'oracle,
  et rapport de leurs normes, sur les mêmes suites de couples.
- **Contraction** : (1/n) log |det| de la jacobienne d'un pas latent (slogdet en float64), le long du déroulé, au couple
  réellement joué. LeHami : (q, p) → (q', p'), n = 64. LeWM : les deux nombres de l'annexe E de LeHami, « full » (carte
  du contexte, n = 3 × 64) et « newest » (∂z_{t+1}/∂z_t, n = 64), jamais l'un sans l'autre.
- **Suites de couples communes à tous les modèles** (pour la fumée) : départ en bas au repos, après les 5 images
  libres ; plan nul, un plan tiré au hasard dans les bornes (graine 0), et à H = 42 le plan optimal de CasADi. Horizons
  9, 21, 42 et 81. La grille complète du protocole (20 départs, tous les 3 images de 9 à 81, fenêtre d'une période)
  attend les vrais modèles de J1.
- **Écart relevé, pas tranché (trou)** : le protocole dit que a0q et b0s ont « les mêmes 8 pas de déroulé supervisés »,
  mais la configuration a0q de LeHami porte `num_preds: 13` (b0s : 8, b3f : 10). À trancher avec les configurations de
  J0 et J1 (tâche 10), avant tout entraînement complet. Les modèles de fumée gardent les configurations de LeHami telles
  quelles.

## 2026-11-16 — tâche 7 : fait (fumée seulement)

- `models/dynamics.py` : adaptateur `LatentModel` pour a0q, b0s et b3f, par le code de LeHami lui-même (encodage,
  gabarit de l'impulsion, `latent_rollout`). Contexte : 4 images pour a0q, 3 images et 2 couples passés pour b0s,
  5 images et 3 couples passés pour b3f (fenêtre de 3 images, retard 1). Grandeurs du coût, σ et son plancher, état
  complet pour la sonde, jacobienne d'un pas. `metrics/sensitivity.py` : sonde, gramien physique, fidélité, contraction.
- **Écart trouvé et corrigé** : le planificateur de LeHami dessine la tige avec L_max = 1,4 m (son jeu à plusieurs
  longueurs) ; notre jeu la dessine avec L_max = 1 m. Avec son rendu, le modèle aurait planifié sur des images jamais vues.
  L'adaptateur dessine comme `data/make_dataset.py` ; `tests/test_dynamics.py` compare au jeu, image par image.
- **Défaut évité** : un contexte construit avec une image de trop peu prenait silencieusement des latents à la fin
  (index négatif). L'adaptateur refuse maintenant ; le test le prouve dans les deux sens.
- **Note de test** : à poids aléatoires, LeWM ignore les couples (couches AdaLN initialisées à zéro), donc un test de
  gradient y passerait même cassé. Les tests donnent une valeur aux poids nuls, et vérifient que le coût dépend bien
  des couples avant de comparer les gradients.
- Modèles de fumée (200 pas, graine 0, `scripts/task7_train_smoke.py`, environ 7 min chacun sur le Mac) ; mesures
  `scripts/task7_smoke.py` → `reports/task7_smoke.md`. Débogage seulement, rien n'est rapporté. Ce qui est vérifié : les
  trois instruments tournent sur un vrai point de sauvegarde ; le pas de LeHami garde le volume à 10⁻⁹ près (contrôle
  de construction, pas un résultat) ; aucune coordonnée plafonnée par σ_min sur les trois modèles de fumée.
- **Pas fait ici** : le prix du pompage (gᵀWg / ‖g‖²) et la grille complète du gramien (20 départs, tous les 3 images,
  fenêtre d'une période), qui attendent les vrais modèles de J1 ; un `past` par épisode quand on planifiera plusieurs
  épisodes LeWM en un lot (raccourci noté dans `models/dynamics.py`).

## 2026-11-16 — tâche 8 : règles écrites AVANT tout réglage du CEM

Écrites le 16/11 vers 10 h (heure de Captain), avant le premier épisode en boucle fermée avec le CEM. Tout se juge sur
l'oracle (latent = (sin θ, cos θ, ω/ω₀), σ = 1), avec l'épisode, la forme « échéance » et λ = 0,1 gelés à la tâche 6.

- **Le CEM** (`planning/cem.py`) suit `CEMSolver.solve` de stable-worldmodel (commit 21446f1) : candidats gaussiens
  autour de la moyenne, la moyenne forcée en candidat 0, élites prises par rang sans poids, moyenne et écart type
  (de population) réestimés sur les élites, nombre d'itérations fixe, plan rendu = moyenne des élites, écart type remis
  à zéro à chaque décision, moyenne de départ = plan précédent décalé de 2 blocs. Repris du portage de LeHami
  (`cem_plan`), car la bibliothèque travaille sur des actions normalisées : écart type de départ u_max / 2 = 2 N·m,
  candidats coupés dans [−u_max, u_max]. Mêmes blocs de 3 images, même coût que le gradient.
- **Compteur** (`planning/budget.py`) : unité = pas de prédicteur évalué, un pas de rétropropagation compte deux
  (protocole). Il compte ce qui tourne vraiment : le gradient paie aussi l'évaluation finale de ses 8 départs (8 × H
  pas, soit 0,7 % de plus que la formule du protocole à la 1ʳᵉ décision et 2,2 % aux suivantes), que la formule laisse
  de côté ; le CEM équitable suit la formule.
- **Budget équitable par décision** : 3 × 8 × (itérations du gradient) déroulés de H images, soit 1 200 déroulés à la
  1ʳᵉ décision et 360 aux suivantes (itérations gelées (50, 15)). Avec un nombre de candidats fixe P, les itérations
  valent (1 200 / P, 360 / P) : P doit diviser 120.
- **Grille** : P ∈ {12 ; 24 ; 40 ; 60 ; 120}, soit itérations (100, 30), (50, 15), (30, 9), (20, 6), (10, 3).
  Élites : 10 % des candidats (le rapport de LeHami et de la bibliothèque, 30 sur 300), arrondi, au moins 2 :
  2, 2, 4, 6, 12.
- **Règle 4, répartition du CEM** (même procédure que la règle 1) : forme « échéance », λ = 0,1, sans bruit, 4 horizons
  × 20 départs, graine du planificateur 0. On garde la répartition qui a le plus d'épisodes « tenu » sur les 80.
  Égalité : le moins d'itérations (le plus de candidats, qui se calculent en parallèle sur la carte).
- **Mesuré pour information, sans rien régler** : le CEM de référence de LeHami (300 candidats, 30 itérations,
  30 élites, 7,5 fois le budget de la 1ʳᵉ décision et 25 fois celui des suivantes), mêmes conditions ; et le compte de
  pas réel par épisode pour le gradient gelé et le CEM retenu.
- **Pas réglé ici (trou)** : la répartition aux niveaux de budget ¼ et 4, pour le gradient (départs ou itérations ?)
  comme pour le CEM. Le protocole ne la fixe pas ; à décider avec la facture, avant J1.

## 2026-11-16 — tâche 8 : résultats et valeur gelée

Script `scripts/task8_cem.py`, tableau dans `reports/task8_cem.md`, épisodes bruts dans `runs/task8/` (ignoré). 28
conditions de 20 épisodes, environ 25 min sur le Mac. Règle 4 appliquée telle qu'écrite.

- **Règle 4, CEM équitable : 120 candidats, 12 élites, itérations (10, 3)** (tenu 53/80, à égalité avec 60 candidats ;
  départagé par le moins d'itérations). Les cinq répartitions tiennent entre 44 et 53 sur 80 : moins de candidats et plus
  d'itérations fait moins bien (12 candidats : 44), au-delà de 60 candidats rien ne change.
- **Gradient gelé, rejoué avec le compteur** : tenu 58/80, comme à la tâche 6 (contrôle de reproduction). Au même budget,
  le gradient tient 5 épisodes de plus que le meilleur CEM, tous à H = 21 (18/20 contre 13/20) ; à 42 et 81, les deux
  tiennent 20/20.
- **CEM de référence de LeHami** (300, 30, 30 ; 18 fois plus de pas par épisode à H = 42) : tenu 53/80, exactement comme
  le CEM équitable retenu. Sur l'oracle, plus de calcul n'achète pas de succès au CEM ; il achète de l'économie.
- **Effort médian des levés** (N²·m²·s, H = 21 / 42 / 81) : gradient 56,4 / 30,4 / 44,9 ; CEM équitable 41,0 / 30,9 /
  27,1 ; CEM de référence 41,0 / 26,4 / 20,2 (l'optimum : 23,9 à 42 images, 11,27 à 81, au départ en bas). À long
  horizon, le CEM lève le pendule avec moins d'effort que le gradient : constat sur l'oracle seulement, pas un résultat.
- **H = 9** : les CEM à peu de candidats tiennent quelques épisodes (2 et 4 sur 20) là où le gradient et les autres
  n'en tiennent aucun ; la forme « échéance » reste faible à cet horizon (tâche 6).
- **Compteur** : à H = 42, 1,35 × 10⁵ pas par épisode pour tout CEM équitable, 1,37 × 10⁵ pour le gradient (son
  évaluation finale), 2,48 × 10⁶ pour la référence. Les secondes du Mac (un cœur) sont indicatives ; la facture se lira
  en secondes de GPU (J1).
- **Valeur gelée avant tout modèle appris** : CEM équitable 120 candidats, 12 élites, (10, 3) itérations au budget 1.
  **Reste ouvert** : la répartition aux budgets ¼ et 4 (gradient et CEM), voir la règle ci-dessus.

## 2026-11-16 — tâche 8 (suite) : les deux trous fermés, règle écrite AVANT le calcul

Captain a demandé de fermer les deux trous ouverts (16/11, 10 h 31).

- **Trou « a0q 13 pas contre 8 » : fermé, ce n'était pas un écart.** `num_preds` ne compte pas les pas de déroulé : il
  fixe la longueur du clip T = history_size + num_preds. Le nombre de pas supervisés se calcule dans le `_forward` de
  chaque modèle (`models/lehami/builders.py`) : LeHami part de l'ancre de son gabarit causal de 4 images et garde 2
  images après sa dernière cible, d'où T = 14 → 14 − 1 − 2 − 3 = 8 pas ; LeWM b0s déroule après ses 3 images de
  contexte, T = 11 → 8 pas ; b3f, T = 13 dont 2 mangées par la fenêtre de 3 images → 8 pas. Les commentaires des trois
  configurations le disent aussi. Le protocole est donc juste : mêmes 8 pas. `tests/test_supervised_steps.py` le
  vérifie sur les fichiers de LeHami, et échoue si a0q prend num_preds = 8.
- **Trou « répartition aux budgets ¼ et 4 » : règle 5, écrite avant le calcul.** Pas d'Adam (0,2), forme « échéance »,
  λ = 0,1, sans bruit, 4 horizons × 20 départs, graine 0 : la même procédure que les règles 1 et 4. Le budget 1 reste
  gelé tel quel (gradient 8 départs (50, 15), CEM 120 candidats (10, 3)).
  - Budget par décision : ¼ → 300 puis 90 déroulés ; 4 → 4 800 puis 1 440 (gradient : départs × itérations × 3).
  - Gradient, ¼ : départs ∈ {1 ; 2 ; 5 ; 10}, itérations (100, 30), (50, 15), (20, 6), (10, 3).
    Gradient, 4 : départs ∈ {16 ; 32 ; 40 ; 80 ; 160}, itérations (100, 30), (50, 15), (40, 12), (20, 6), (10, 3).
  - CEM, ¼ : candidats ∈ {6 ; 10 ; 15 ; 30}, itérations (50, 15), (30, 9), (20, 6), (10, 3).
    CEM, 4 : candidats ∈ {48 ; 96 ; 160 ; 240 ; 480}, itérations (100, 30), (50, 15), (30, 9), (20, 6), (10, 3).
    Élites : 10 % des candidats, arrondi, au moins 2 (règle 4).
  - Comme pour la règle 4, les grilles vont de (100, 30) à (10, 3) itérations, dans le rapport 10 : 3 de la 1ʳᵉ
    décision aux suivantes, avec des répartitions qui tombent juste (nombres entiers).
  - Choix, pour chaque planificateur et chaque niveau : le plus d'épisodes « tenu » sur 80 ; égalité : le moins
    d'itérations (précédent : règles 1 et 4).

## 2026-11-16 — tâche 8 (suite) : résultats de la règle 5 et valeurs gelées

`scripts/task8_cem.py niveaux`, tableau ajouté à `reports/task8_cem.md`, 18 répartitions × 4 horizons × 20 épisodes,
environ 25 min sur le Mac. Règle 5 appliquée telle qu'écrite.

- **Gelé, budget ¼** : gradient 5 départs, (20, 6) itérations (tenu 61/80) ; CEM 30 candidats, 3 élites, (10, 3)
  (tenu 51/80).
- **Gelé, budget 4** : gradient 40 départs, (40, 12) itérations (tenu 57/80, à égalité avec 16 départs (100, 30),
  départagé par le moins d'itérations) ; CEM 480 candidats, 48 élites, (10, 3) (tenu 57/80).
- **Lecture, sur l'oracle seulement** : le CEM gagne avec le budget (51, 53, 57 sur 80 aux niveaux ¼, 1, 4) ; le
  gradient non (61, 58, 57). Tous les écarts tiennent à H = 9 et 21 : aux horizons de la facture (42 et 81), les
  répartitions retenues tiennent 20/20 aux trois niveaux. Sur la vraie physique, la facture ne distingue donc rien :
  elle ne prendra son sens que sur les modèles appris, plus difficiles. Le CEM retenu a partout le moins d'itérations
  de sa grille (10, 3) : plus de candidats vaut mieux que plus d'itérations, à tous les budgets.
- **À évaluer (pas adopté, règle 26)** : au budget ¼, le gradient à 5 départs et (20, 6) tient plus que le gradient
  gelé au budget 1 (8 départs, (50, 15)). La règle 1 n'avait pas essayé d'autres nombres de départs. Le gelé du budget 1
  reste tel quel ; seul Captain peut le rouvrir.

## 2026-11-16 — tâche 8 (suite) : vérification du gradient au budget 1, règle écrite AVANT le calcul

Captain a demandé de vérifier le point « à évaluer » (16/11, 10 h 52) : la règle 1 a réglé le pas et les itérations
du gradient à 8 départs, sans essayer d'autres nombres de départs.

- **Règle 6** : gradient Adam pas 0,2, budget 1 (1 200 puis 360 déroulés par décision), départs ∈ {4 ; 5 ; 8 ; 10 ;
  20 ; 40}, itérations (100, 30), (80, 24), (50, 15), (40, 12), (20, 6), (10, 3). Forme « échéance », λ = 0,1, sans
  bruit, 4 horizons × 20 départs, **deux graines du planificateur (0 et 1)**, pour voir si un écart de quelques
  épisodes dépasse le bruit du tirage.
- **Lecture** : tenu sur les 160 épisodes. Le gelé (8 départs, (50, 15)) n'est remplacé que si une autre répartition
  tient plus à chacune des deux graines ; sinon, l'écart est mis sur le compte du tirage et le gelé reste. Égalité :
  le moins d'itérations. Le résultat est une recommandation à Captain : seul Captain change une décision gelée.

## 2026-11-16 — tâche 8 (suite) : résultat de la règle 6, le gelé du budget 1 reste

`scripts/task8_cem.py gradient`, tableau ajouté à `reports/task8_cem.md`, 12 conditions, environ 10 min.

- **Aucune répartition ne bat le gelé aux deux graines.** Tenu sur 160 épisodes (graine 0 + graine 1) : 8 départs
  (50, 15) 58 + 57 = 115 ; 10 départs 55 + 59 = 114 ; 5 départs 56 + 57 = 113 ; 20 départs 57 + 56 = 113 ; 4 départs
  54 + 54 = 108 ; 40 départs 47 + 52 = 99. Le gelé (graine 0 : 58, comme aux tâches 6 et 8) reste en tête du total.
- **Le bruit du tirage vaut quelques épisodes** : la même répartition change jusqu'à 4 épisodes sur 80 d'une graine à
  l'autre. Les 61/80 du budget ¼ (5 départs, (20, 6), graine 0) tombent dans ce bruit : le point « à évaluer » est
  fermé, sans changement. Seuls les extrêmes se distinguent : 40 départs × (10, 3) itérations, trop peu de descente,
  est nettement moins bon (99/160).
- **À retenir pour la facture de J1** : un écart de moins d'environ 5 épisodes sur 80 entre deux planificateurs ou deux
  budgets ne se lit pas sur une seule graine du planificateur.

## 2026-11-16 — tâche 9 : GRASP, règles écrites AVANT tout calcul en boucle fermée

Écrites le 16/11 vers 11 h 10 (heure du Mac ; « 12 h » écrit d'abord était faux, corrigé après relecture), avant le premier épisode en boucle fermée avec GRASP. Tout se juge sur
l'oracle (latent = (sin θ, cos θ, ω/ω₀), σ = 1), avec l'épisode, la forme « échéance » et λ = 0,1 gelés à la tâche 6.

- **GRASP** (`planning/grasp.py`) suit `GRASPSolver.solve` du dépôt officiel le-wm-grasp (commit 94be3c4, MIT, cloné
  dans `third_party/`) : états virtuels s₁ … s_{N−1} entre l'état observé et le but, partis de la droite ; un Adam sur
  les états (pas lr_s) et les couples (pas lr_a) ; perte relâchée = Σ_t d(f(sg(s_t), u_t), s_{t+1}) + Σ_t d(f(sg(s_t),
  u_t), g), l'état d'entrée de chaque pas coupé du gradient ; bruit de Langevin sur les états virtuels après chaque pas ;
  toutes les I itérations, une synchro de G pas d'Adam (pas lr_sync) sur le déroulé complet, puis un Adam neuf. Ajouté
  (protocole) : d = notre distance au but normalisée par σ, notre effort dans les deux pertes, projection dans
  [−u_max, u_max] après chaque pas, plusieurs départs (plan précédent décalé de 2 blocs + tirages uniformes) dont on
  garde le meilleur au coût complet, comme le gradient. Laissés de côté : la synchro par CEM et le calendrier de
  décroissance (éteints par défaut dans le code officiel). Un pas de f = un bloc de 3 images ; sur l'oracle, f est la
  vraie physique sur 3 images.
- **Gardés tels quels du code officiel** : lr_s = 0,1, bruit 0,005, poids du but 1, rapport des pas lr_a : lr_sync = 1 : 10.
- **Compteur** : un pas relâché coûte comme une itération du gradient (N pas d'un bloc avec rétropropagation, soit
  3 déroulés de H images par départ) ; un pas de synchro aussi. Par décision : 3 × S × cycles × (I + G) déroulés, plus
  l'évaluation finale de chaque départ (comme le gradient). Budget 1 = 1 200 puis 360 déroulés, soit 400 puis 120
  « pas » (relâchés ou de synchro) à répartir entre les S départs.
- **Grille au budget 1 (règle 7)** : cycles (10m, 3m) (le rapport 10 : 3 des budgets), I : G = 4 : 1 (le plus proche
  du 50 : 10 officiel qui tombe juste), I + G = 40 / (S × m). (S, m) ∈ {(1, 1) ; (1, 2) ; (1, 4) ; (2, 1) ; (2, 2) ;
  (2, 4) ; (4, 1) ; (4, 2) ; (8, 1)}, soit des cycles de 40, 20, 10 ou 5 pas. Pas des couples : (lr_a, lr_sync) ∈
  {(0,005 ; 0,05) : les valeurs officielles telles quelles ; (0,02 ; 0,2) : les mêmes mises à l'échelle de nos couples,
  × u_max = 4, ce qui redonne pour la synchro le pas gelé du gradient}. 18 réglages.
- **Règle 7** : forme « échéance », λ = 0,1, sans bruit, 4 horizons × 20 départs, **deux graines du planificateur (0 et
  1)** (le tirage bouge jusqu'à 4 épisodes sur 80, règle 6). On garde le réglage qui a le plus d'épisodes « tenu » sur
  les 160. Égalité : le plus de départs (le moins de pas en série), puis les pas officiels tels quels.
- **Règle 8, budgets ¼ et 4** (pas des couples retenus à la règle 7, même procédure, deux graines) : ¼ = 100 puis 30 pas,
  (S, m) ∈ {(1, 1) ; (1, 2) ; (2, 1)} ; 4 = 1 600 puis 480 pas, (S, m) ∈ {(1, 1) ; (1, 4) ; (4, 1) ; (4, 4) ; (16, 1) ;
  (16, 2) ; (32, 1)}. Mêmes cycles (10m, 3m), I : G = 4 : 1, I + G = (pas par départ) / (10m).
- **Mesuré pour information, sans rien régler** : GRASP réglé comme le code officiel (1 départ, 750 pas, synchro de
  10 pas toutes les 50, pas officiels ; 2,25 fois le budget de la 1ʳᵉ décision et 7,5 fois celui des suivantes), mêmes
  conditions, deux graines ; le compte de pas réel par épisode.
- **Lecture** : un écart de moins d'environ 5 épisodes sur 80 entre GRASP et le gradient ou le CEM ne se lit pas (règle 6).
  Sur l'oracle, f est exact : ce réglage ne dit rien de la rivale « relaxation » (elle se juge sur les modèles appris, J1).

## 2026-11-16 — tâche 9 : résultats de GRASP et valeurs gelées

`scripts/task9_grasp.py` puis `scripts/task9_grasp.py niveaux`, tableaux dans `reports/task9_grasp.md`, épisodes bruts
dans `runs/task9/` (ignoré). 38 + 2 réglages × 4 horizons × 20 épisodes × 2 graines, environ 2 h 30 sur le Mac (partagé
avec la confirmation de CTE). Règles 7 et 8 appliquées telles qu'écrites.

- **Règle 7, gelé au budget 1 : 1 départ, cycles (10, 3) de 32 pas relâchés + 8 pas de synchro, pas × u_max**
  (lr_a 0,02, lr_sync 0,2) : tenu 53 + 52 = 105/160. Les pas officiels tels quels font nettement moins bien
  (27 à 42/80) : sur nos couples en N·m, ils sont 4 fois trop petits. Avec les pas mis à l'échelle, les 9 partages
  tiennent entre 93 et 105/160 ; plus de départs fait moins bien (4 départs : 97 et 98, 8 départs : 93), tout l'écart est à H = 9 et 21.
- **Règle 8, gelé** : budget ¼ = 1 départ, cycles (10, 3) de 8 + 2 pas (80/160 : 40 à chaque graine, rien à H = 9
  et 21) ; budget 4 = 4 départs, cycles (10, 3) de 32 + 8 pas, soit 4 copies du réglage du budget 1 (114/160).
- **Réglage du code officiel, pour information** (1 départ, 750 pas, synchro de 10 pas toutes les 50, pas officiels ;
  5,5 fois plus de pas par épisode à H = 42) : 53 + 55 = 108/160, à peine plus que le gelé.
- **Lecture, sur la vraie physique seulement** : au budget 1, GRASP tient 105/160, le gradient 115/160 (règle 6) et
  le CEM 53/80 à la graine 0 ; l'écart tient tout entier à H = 21 (12 à 13/20 pour GRASP, 18 pour le gradient). À 42 et
  81 images, les trois tiennent 20/20. GRASP gagne avec le budget (80, 105, 114), comme le CEM et pas comme le gradient.
  Effort médian des levés, graine 0 (H = 21 / 42 / 81) : 39,1 / 37,4 / 52,9, le plus élevé des trois planificateurs à
  81 images (gradient 44,9, CEM équitable 27,1). Sur la vraie physique, f est exact : rien ici ne juge la rivale
  « relaxation », qui se lit sur les modèles appris (J1).
- **Pour J1** : GRASP a besoin d'un pas d'un bloc du modèle, `step(s, u)`, sur un état qu'on peut optimiser. Sur
  l'oracle c'est (sin θ, cos θ, ω/ω₀) ; pour a0q ce sera (q, p), pour b0s et b3f les latents du contexte avec les
  couples passés. `models/dynamics.py` n'offre pas encore ce pas : à écrire avant l'évaluation de J1 (trou ouvert).

## 2026-11-16 — tâche 10 : configurations J0/J1 et lanceur Modal (fait sur le Mac, rien lancé sur Modal)

Captain a demandé de faire la tâche 10 dans le même fil, « proprement, pour ne pas avoir de problèmes plus tard »
(16/11, 11 h 06).

- **Runs** (`run/train.py`, `RUNS`) : J0 = a0q et b0s, graine 0, sur le jeu de LeHami ; J1 = a0q, b0s et b3f, graines
  0 à 4, sur le pendule faible (protocole, « Graines, tailles et budget »). Configurations de LeHami telles quelles
  (35 époques, lot 32, bf16-mixed sur GPU) ; seuls changent le jeu, le découpage, la graine et le suffixe.
- **Découpage** : J0 garde le fichier de LeHami (`split_pendulum_swingup_episode_srnn_K80_val.15_seed42.json`). J1 :
  même commande `data_prep.py` que LeHami (episode_srnn, 70/15/15 %, 80 images, graine 42 du découpage, réglé par
  précédent : LeHami), écrite dans `configs/` (630/135/135 épisodes). La graine 0 des données (protocole) reste celle
  de la génération du jeu.
- **Jeu de J0** : régénéré avec le script de LeHami et les arguments de `prepare_actuated_data.sh`, dans
  `data/pendulum_swingup.h5` (ignoré par git), sha256 20616c1e…; l'empreinte d'origine 9ae8f830… ne se reproduit pas
  avec nos bibliothèques HDF5 (écart déjà noté à la tâche 3 ; contenu identique à la sortie du script). Pendule faible :
  005254c6…. `train.py` ne vérifie pas l'empreinte du manifeste.
- **Deux faits vérifiés sur le Mac avant d'écrire le lanceur** (entraînement de a0q réduit à 3 lots par époque) :
  1. stable-pretraining 0.1.8 n'écrit pas les points de sauvegarde dans le dossier de LeHami mais dans un dossier neuf
     `$SPT_CACHE_DIR/runs/<date>/<heure>/<id>/checkpoints/` à chaque lancement : le lanceur cherche le `last.ckpt` le
     plus récent là, avec un cache par run, puis copie `best.ckpt` et `last.ckpt` à côté du `config.yaml` de LeHami.
  2. La reprise `resume_from` de LeHami restaure tout (optimiseur, programmateur, époque) : Lightning écrit « Restored
     all states » et repart à l'époque suivante, bien que le Manager affiche `weights_only=True` (c'est le mode de
     lecture sûr de torch.load, pas une reprise partielle).
  Le meilleur point est lu dans l'état du rappel de sélection du dernier `last.ckpt` (il peut dater d'un lancement
  précédent). Une `AttributeError` (`_thread.RLock`) s'affiche à la fermeture de chaque entraînement, code de sortie
  0 : sans effet.
- **Modal** (`scripts/modal_train.py`) : un conteneur par run, Volume `sld-train` (jeux, points de sauvegarde, caches,
  journaux), jeu copié sur le disque local du conteneur, 24 h maximum, relance automatique après préemption (et 2
  essais en cas d'erreur), conteneur neuf à chaque essai. Image : Python 3.12, `uv sync --frozen` sur notre `uv.lock`
  avec `third_party/` copié sans `.git`. GPU par défaut L40S ; le T4 est refusé (pas de bf16). Sans `--go`, le script
  affiche le plan et ne lance rien. Le correctif MPS reste dans LeHami : il est équivalent sous CUDA (même gradient).
- **Pas encore vérifié** : l'image Modal n'a jamais été construite et rien n'a tourné sur Modal. Le test de fumée sur
  processeur (`--smoke --go` : 1 époque, puis relance à 2 époques qui doit reprendre à l'époque 1, quelques centimes)
  attend l'accord de Captain.
- **Fumée sur Modal faite (16/11, accord de Captain à 11 h 37)** : image construite, jeu de J0 envoyé, 1 époque puis
  relance à 2 époques : la relance n'a entraîné que l'époque 2, points publiés. Elle a révélé un défaut, corrigé :
  Lightning note le meilleur point sous le montage interne du Volume (`/__modal/volumes/<id>/…`), qu'un autre
  conteneur ne voit pas ; `publish` le ramène dans le cache du run (test dans les deux sens). Nettoyage demandé par
  Captain : Volume `sld-train` supprimé, applications arrêtées. Modal n'a pas de commande pour effacer une image.

## 2026-11-16 — tâche 9 (suite) : le pas d'un bloc pour GRASP sur les trois modèles (trou fermé)

Captain a demandé de fermer ce trou avant J0 (16/11, 13 h 19).

- **`LatentModel.block_step(s, u, u_prev, last)`** (`models/dynamics.py`) : 3 images sous le couple u depuis un état
  plat, avec les mêmes appels au prédicteur que le déroulé de LeHami (`latent_rollout`), un couple par ligne.
  État optimisé par GRASP (`flat`) : a0q (q, p) ; b0s et b3f leurs h = 3 latents de contexte. LeWM associe à chaque
  case du contexte le couple joué à son instant : ce sont ceux du bloc précédent (`u_prev`), puisqu'un contexte finit
  toujours dans un même bloc tenu (une décision toutes les 2 blocs). b3f a un retard d'encodeur d'une image : le
  dernier bloc du plan (`last`) fait un pas de plus, comme le déroulé qui va jusqu'à l'instant du but ; les couples
  nécessaires sont déjà dans la fenêtre. Cible finale : `goal_state()` (le clip debout au repos) ; distance avec
  `state_sigma()` (σ du coût pour a0q, σ de z répété sur les 3 cases pour LeWM).
- **GRASP** : `step(s, u, u_prev, last)` ; le couple du bloc précédent fait partie de l'état et est coupé du gradient
  comme lui (règle de GRASP : chaque pas n'optimise que son propre couple). `plan_grasp(..., u_past=)` donne le couple
  joué juste avant la décision. Sur l'oracle rien ne change : condition gelée rejouée à l'identique (bit pour bit).
- **Tests dans les deux sens** (`tests/test_dynamics.py`) : N blocs enchaînés = déroulé de LeHami pour a0q, b0s et
  b3f ; chaque modèle échoue sur le défaut qui le concerne (a0q : une image par bloc au lieu de 3 ; b0s : couples du
  contexte oubliés ; b3f : pas de rattrapage du retard). GRASP planifie de bout en bout sur a0q et b3f (poids
  aléatoires) et échoue quand les couples ne bougent pas.
- **Limite notée** : pour b3f, le compteur compte 3 pas par bloc et H par déroulé, alors que le modèle en fait 1 de plus
  au dernier bloc et H + 1 au déroulé (écart de 1/H, le même pour tous les planificateurs).

## 2026-11-16 — relecture indépendante du socle avant J0 (demande de Captain, 13 h 56)

Relecture en lecture seule par un agent Fable 5.2 (tâches 1 à 10, résultats, page, passation), sans relancer de calcul.
Verdict : socle scientifique conforme (coût, trois planificateurs, compteur, boucle fermée, mesures ; tous les totaux
recoupés entre JOURNAL, rapports, page et passation ; `block_step` dérivé à la main) ; corrections avant J0.

- **Corrigé, bloquant : meilleur point après une reprise.** Lightning ne recharge pas le meilleur score quand le
  dossier change ; chaque lancement ne connaît donc que son propre meilleur. Vérifié sur `runs/task10_resume` :
  lancement 1, 0,4498 ; lancement 2 (repris), 0,5558 et pointe vers son propre `best.ckpt`. `publish` prend maintenant
  le meilleur de tous les lancements (`best_over_launches`) ; test sur la disposition réelle des dossiers, qui échoue
  si l'on ne lit que le dernier lancement. La phrase de la tâche 10 « il peut dater d'un lancement précédent » était
  fausse.
- **Corrigé : exposition financière sur Modal.** Plafond 4 h par run (estimation 0,8 h, à réajuster après J0) au lieu
  de 24 h, 1 réessai au lieu de 2 ; runs lancés par `spawn` (ils continuent si le Mac dort).
- **Corrigé : réglages gelés centralisés** dans `planning/frozen.py` (forme, gradient, CEM, GRASP aux budgets ¼, 1,
  4), avec un test qui vérifie que chacun coûte exactement son budget. Les défauts des fonctions restent les valeurs
  provisoires de la tâche 5 : J1 lira `frozen.py`.
- **Corrigé : tests dont le cas cassé ne pouvait pas échouer** (compte de deux décisions en CEM et GRASP, époques
  cibles, meilleur point) : remplacés par de vraies versions cassées. Le test Modal est renommé : il ne teste que le
  refus du T4.
- **Corrigé : heure de la règle 7** (11 h 10 et non 12 h ; la grille a commencé à 11 h 14). **Règle de travail
  adoptée** : à partir de J0, chaque règle est commitée seule, avant son calcul, pour que l'antériorité se lise dans git.
- **Noté, sans changement** : un `last.ckpt` tronqué n'est pas traité, car stable-pretraining écrit ses points par
  écriture atomique (`atomic_save`, renommage) ; un run repris n'est pas identique bit pour bit à un run continu
  (`seed_everything` rejoué), sans biais.
- **Ouvert, question à Captain** : (1) une fumée GPU de la vraie image (L4, quelques centimes) avant J0 ; (2) le poids
  de l'effort dans la perte relâchée de GRASP, N fois plus faible que dans J (sommes sur N blocs), ce qui peut
  expliquer l'effort le plus élevé de GRASP à 81 images ; (3) la lecture de la porte de J0.
- **Cibles de J0, écrites avant tout entraînement** (papier de LeHami, arXiv 2610.15267, moyenne ± écart type sur 3
  graines ; notre J0 n'a qu'une graine, comparée à moyenne ± 2 écarts types) :
  - Table 1, sonde à l'ancre, partie test, MAE θ (10⁻² rad) / MAE ω (rad/s) / R²(ω). LeHami : ridge 23,0 ± 2,0 /
    1,168 ± 0,001 / 0,491 ± 0,005 ; 25-NN 6,8 ± 1,8 / 0,419 ± 0,045 / 0,889 ± 0,024 ; MLP 2,9 ± 0,4 / 0,184 ± 0,019 /
    0,987 ± 0,004. LeWM (W = 1) : ridge 1,4 ± 0,1 / 2,422 ± 0,001 / −0,014 ± 0,001 ; 25-NN 1,1 ± 0,0 / 2,508 ± 0,002
    / −0,103 ± 0,001 ; MLP 1,9 ± 0,1 / 2,419 ± 0,001 / −0,011 ± 0,001.
  - Table 2, succès au but 30 pas plus loin, CEM 300 × 30 × 30, 50 épisodes test × 3 graines du planificateur. LeHami :
    position 0,480 ± 0,084 (R = 9) ; vitesse 0,527 ± 0,019 (R = 6) ; les deux 0,304 ± 0,088 (R = 6). LeWM W = 1 :
    position 0,800 ± 0,019 (R = 9) ; vitesse 0,184 ± 0,027 (R = 15) ; les deux 0,142 ± 0,033 (R = 9). Planchers
    (u = 0) : 0,060 / 0,240 / 0,040.
  - Plusieurs fenêtres sont très étroites (écart type 0,001 ou 0,002 sur des MAE de LeWM) : leur lecture est la
    question (3) à Captain. Le code d'évaluation est celui de LeHami ; le pont vers nos points reste à écrire.

## 2026-11-16 — le pont vers l'évaluation de LeHami (porte de J0), vérifié de bout en bout sur le Mac

`run/evaluate_j0.py` et `scripts/j0_evaluate.py` lancent les scripts de LeHami tels quels (`run_eval`,
`dump_probe_fit_scatter`, `fit_capacity_probes` pour la table 1 ; `plan_pendulum_swingup` aux paliers R = 15, 9, 6 avec
CEM 300 × 30 × 30 pour la table 2) sur nos `best.ckpt`, puis écrivent `j0_gate.md` (une ligne par cellule : nous,
papier, dans ± 2 écarts types, compte pour la porte).

- **Lecteurs validés sur les données brutes du papier** (`paper_figures/data/actuated_pendulum`, 3 graines) : ils
  retrouvent les tables 1 et 2 imprimées. Table 2 à l'arrondi près (écart type de population, comme le carnet du
  papier). Table 1 à 0,6 unité imprimée près : le papier imprime 2,9 pour le MLP θ de LeHami là où les données donnent
  2,951 (arrondi du carnet, pas une erreur de lecture). Versions cassées qui échouent : sonde lue sur la partie
  entraînement, tolérances θ et ω inversées.
- **Fumée de bout en bout** (`runs/j0_smoke`, non suivi par git) : deux points minuscules (1 époque, 3 lots) puis toute
  la chaîne avec 2 épisodes et 1 graine du planificateur. Tout tourne et le rapport s'écrit ; la porte dit « NON
  franchie », ce qui est attendu pour des modèles non entraînés (preuve que la porte peut échouer).
- **Durée mesurée sur le processeur du Mac** : 6 à 7 s par résolution pour LeHami, 42 à 68 s pour LeWM. La vraie table 2
  fait 150 résolutions par palier et par modèle (2 paliers chacun), soit environ 35 min pour LeHami et 3,5 à 5,5 h
  pour LeWM. À faire sur le GPU juste après l'entraînement, ou de nuit sur le Mac avec l'accord de Captain.

## 2026-11-16 — réponses de Captain aux 3 questions avant J0 (15 h 50), règles écrites AVANT leurs calculs

Règle générale de Captain (15 h 50) : un défaut connu se corrige tout de suite, même dans une pièce pas encore utilisée,
pour que chaque brique soit solide et qu'une erreur nouvelle vienne forcément du dernier ajout.

- **(1) Fumée GPU de la vraie image : oui.** `modal_train.py --smoke --gpu` (carte L4, mêmes 3 lots par époque que la
  fumée processeur, 1 époque puis relance à 2, rangée sous smoke/), puis suppression du Volume et `modal app list`.
- **(2) GRASP, poids de l'effort dans la perte relâchée : corrigé maintenant.** L'écart au but y est sommé sur les N pas
  et l'effort ne l'était qu'une fois ; l'effort est maintenant multiplié par N (`relaxed_loss`), ce qui redonne le
  rapport but : effort de J. La synchro, sur le déroulé complet, ne change pas. **Règle (écrite avant le calcul)** : les
  règles 7 et 8 de la tâche 9 sont refaites telles qu'écrites (mêmes 18 réglages au budget 1, mêmes grilles aux budgets
  ¼ et 4, deux graines, même départage), ainsi que le réglage du code officiel pour information ; les anciens épisodes
  vont dans `runs/task9_effort_x1/` (non suivi) et ne sont pas réutilisés. Les nouveaux réglages gelés remplacent les
  anciens dans `planning/frozen.py`, même s'ils sont moins bons ; on rapporte côte à côte les tenus et l'effort médian
  avant et après. Environ 2 h 30 sur le Mac (nohup + caffeinate).
- **(3) Porte de J0 : décident les 6 succès de la table 2 et les 6 R²(ω) de la table 1** (défaut de
  `gate(cells=("table2", "r2_omega"))`). Rapportées sans décider : les 12 autres cases de la table 1, MAE θ et MAE ω
  des 3 sondes pour les 2 modèles, dont les fenêtres sont souvent trop étroites pour une seule graine (écart type
  0,001 à 0,002 sur les MAE ω de LeWM, 0,0 sur la MAE θ du kNN de LeWM).

## 2026-11-16 — GRASP refait avec l'effort compté N fois (résultats, valeurs gelées)

`scripts/task9_grasp.py` puis `niveaux`, lancés à 16 h 14 (nohup + caffeinate), finis vers 17 h 46 ; tableaux dans
`reports/task9_grasp.md` (l'ancienne version reste dans git, commit c3df9ce), épisodes dans `runs/task9/`, anciens dans
`runs/task9_effort_x1/`. Règles 7 et 8 appliquées telles qu'écrites.

- **Règle 7, gelé au budget 1 : 2 départs, cycles (40, 12) de 4 pas relâchés + 1 de synchro, pas × u_max** : tenu
  106/160, à égalité avec l'ancien gelé (1 départ, 32 + 8, 106/160 lui aussi) ; le départage de la règle (le plus de
  départs) choisit 2 départs. Les 18 réglages bougent de 0 à 8 sur 160, sous le bruit d'une graine (règle 6).
- **Règle 8 : budgets ¼ et 4 inchangés** (1 départ, 8 + 2, 80/160 ; 4 départs, 32 + 8, 114/160).
- **L'effort baisse nettement, comme attendu.** Même réglage, avant puis après (code officiel, pour information) :
  effort médian des levés 83,3 → 57,8 à H = 21 et 73,0 → 53,0 à H = 81 (−30 %), tenu 108 → 105/160. Gelé à gelé, à
  H = 81 : 52,9 → 42,7, sous le gradient (44,9), au-dessus du CEM équitable (27,1). GRASP n'est plus le planificateur
  le plus dépensier à 81 images ; le défaut expliquait bien une part de son effort.
- `planning/frozen.py` reprend les sorties du calcul (vérifié égal à `runs/task9/frozen*.json`), test mis à jour.

## 2026-11-16 — fumée GPU de toute la porte de J0 (accord de Captain pour un petit test GPU, 15 h 50)

`SLD_GPU=L4 modal_train.py --smoke --gpu --evaluate --go` : deux points minuscules (a0q, b0s), puis les tables 1 et 2 de
LeHami sur GPU avec 2 épisodes et 1 graine du planificateur. Tout tourne ; le rapport s'écrit (`runs/j0_eval_smoke/`,
non suivi) et la porte dit « NON franchie », attendu pour des modèles non entraînés. Modal nettoyé ensuite.

- **Un premier essai a été coupé** (16 h 22 – 17 h 24) : la session qui l'avait lancé s'est fermée, Modal a annulé
  l'évaluation (« local client disconnected »). Relancé avec nohup + caffeinate ; un `modal run` qui attend un résultat
  doit toujours être détaché ainsi (noté dans `docs/modal.md`).
- **Attente des cartes** : à cette heure, chaque appel a attendu une L4 libre (jusqu'à 26 min).
- **Durées mesurées sur L4** : la table 1 est un coût fixe (sondes ajustées sur les 630 épisodes d'entraînement, quelle
  que soit la taille du modèle) : environ 40 min pour les deux modèles (début du conteneur 18 h 35, fin 19 h 17, moins
  la table 2). Table 2 : 17 à 28 s par palier pour 2 épisodes ; la vraie en fait 150, soit au plus ~1 h 45 sur L4 si
  tout le temps croît avec le nombre d'épisodes. Porte complète : au plus ~2 h 30 sur L4, sous le plafond de 4 h.

## 2026-11-16 — quelle carte pour J0 : une époque complète chronométrée (accord de Captain, 19 h 51)

`modal_train.py --bench` : une vraie époque de J0 par modèle (lots de 32 de LeHami, inchangés, bf16 mixte), chaque carte
dans son dossier ; une mesure par carte, première époque comprise (démarrage inclus). Modal nettoyé ensuite.

| Carte | $/h (GPU + 4 cœurs + 16 Go) | a0q / époque | b0s / époque | 35 époques a0q | 35 époques b0s | Total J0 |
| --- | --- | --- | --- | --- | --- | --- |
| L4 | 1,12 | 186 s | 326 s | 1,81 h | 3,17 h | 5,55 $ |
| L40S | 2,27 | 88 s | 137 s | 0,85 h | 1,33 h | 4,95 $ |
| A100 40 Go | 2,42 | 141 s | 243 s | 1,37 h | 2,36 h | 9,01 $ |

- **Retenu : L40S** (le défaut du lanceur) : la plus rapide et la moins chère au total ; 2,1 à 2,4 fois plus rapide que
  la L4, ce qui dépasse son écart de prix (2,0). L'A100 est plus lente que la L40S sur ces petits lots. Sur L4, b0s
  frôlerait le plafond de 4 h.
- Première époque complète sur GPU : elle tourne pour les deux modèles (dernière vérification avant J0). Le chronométrage
  a coûté environ 0,6 $.

## 2026-11-16 — à faire avant les prochains entraînements (demande de Captain, 21 h 51)

- **Journalisation propre et suivie pendant les runs** : mesures détaillées à chaque époque (pertes par terme, rangs,
  écarts types, normes de gradient, temps), dans un fichier lisible pendant le calcul, pour voir l'évolution et arrêter
  tôt si les résultats sont aberrants ou si une erreur apparaît, au lieu de brûler le budget jusqu'à la fin.
- **Garde-fou intégré au lanceur** : celui de J0 (`runs/j0_guard.py`, non suivi, ajouté pendant le run : arrêt sur
  NaN/inf ou erreur de prédiction > 2 × son meilleur deux époques de suite, alerte sans arrêt après 15 min sans époque)
  devient une partie de `scripts/modal_train.py`, testée dans les deux sens, avant J1.

## 2026-11-16 — J0 : entraînements sur L40S et porte FRANCHIE (feu vert de Captain, 21 h 05)

- **Entraînements** (`--stage J0 --go`, L40S, 21 h 05 → 22 h 46) : 35/35 époques chacun, sans coupure ni reprise.
  a0q : 120 s par époque (le chronométrage disait 88 s), erreur de prédiction de validation 0,084 → 0,042 (meilleure
  0,0415, époque 30). b0s : 145 s par époque, 0,155 → 0,016 (encore en baisse à la fin). Garde-fou (`runs/j0_guard.py`)
  jamais déclenché. Coût ≈ 6 $ (71 + 87 min de L40S).
- **Porte** (`--evaluate --go`, L40S, 22 h 48 → 23 h 48, ≈ 2,3 $) : rapport `reports/j0_gate.md`, travail dans
  `runs/j0_eval/` (non suivi). **Les 12 cases qui décident sont dans ± 2 écarts types du papier : porte franchie.**
  Table 2 : a0q 0,573 / 0,547 / 0,360 (papier 0,480 / 0,527 / 0,304) ; b0s 0,813 / 0,160 / 0,173 (papier 0,800 /
  0,184 / 0,142). R²(ω) : a0q 0,482 / 0,876 / 0,988 (papier 0,491 / 0,889 / 0,987) ; b0s −0,013 / −0,104 / −0,011
  (papier −0,014 / −0,103 / −0,011). Cases rapportées sans décider : 10 sur 12 dans la fenêtre ; les 2 ratées sont
  celles qu'on attendait trop étroites (MAE ω ridge de a0q 1,173 contre 1,168 ± 0,001 ; MAE θ kNN de b0s 1,087 contre
  1,100 ± 0,000).
- **Après** : points rapatriés (`runs/modal/checkpoints/`, caches dans `runs/modal_spt/`, non suivis), Volume supprimé,
  aucune app ni conteneur en cours. Coût total de J0 ≈ 8,3 $ (plus ≈ 1,5 $ d'essais et de chronométrage dans la journée).

## 2026-11-17 — analyse de J0 (demande de Captain, 16/11, 23 h 37)

Analyse complète dans `reports/j0_analyse.md` (16 constats, 5 ouverts), scripts dans `reports/j0_analyse/`, relecture
indépendante (Codex, fichiers seuls, 12 constats, tous repris) dans `reports/j0_analyse/codex/relecture.txt`. Aucun GPU.

- **Statut de la porte** : condition des tables satisfaite (12/12 dans la fenêtre imprimée ; 11/12 sur les graines brutes
  du papier avec l'écart type d'échantillon). Condition du devis : pas faite. La porte de J0 reste ouverte jusqu'au devis.
- **Au-delà des 12 chiffres** : sur les mêmes 50 épisodes, nos succès suivent ceux de chaque graine du papier
  (corrélation 0,56) au moins autant que ses graines entre elles (0,47). Notre LeHami planifie un peu mieux que le papier
  (au-dessus de ses 3 graines dans 5 cases sur 6), cause inconnue, une seule graine.
- **Défaut trouvé et corrigé** : les sorties de `run_eval.py` (sondes et déroulé à chaque pas k) s'écrivent dans
  `third_party/LeHami/.../results/`, qui ne sortait pas du conteneur Modal : les mesures du déroulé de nos vrais points
  (premier risque du protocole) sont perdues. Les fichiers locaux du même nom venaient de la fumée du 16/11 à 14 h 41
  (rangés dans `runs/j0_smoke/lehami_results_fumee/`) ; lus d'abord comme ceux de J0, ils donnaient un déroulé aberrant.
  `evaluate_j0.py` garde maintenant les sorties de chaque modèle dès qu'elles existent, même si une étape suivante échoue
  (`keep_results`), et vide `results/<exp>` avant d'évaluer en échouant s'il reste quelque chose (`fresh_results` :
  `run_eval.py` reprend une sonde en cache sans vérifier de quel point elle vient). Tests dans les deux sens, dont la
  chaîne complète avec une coupure simulée ; suite complète 104/104.
- **Reste à mesurer sur les vrais points de J0, avant J1** : déroulé jusqu'à 76 pas avec le R² de la position latente
  (seuil 0,5), erreur à un pas selon la vitesse et l'angle, part des coordonnées plafonnées du coût (règle de la tâche 7),
  poids de la vitesse dans le coût de LeWM ; gramien et fidélité des sensibilités. Mac (long) ou ≈ 1 $ sur L40S : choix
  de Captain.
- **Pour le devis de J1** : 1,2 h (a0q) et 1,4 h (b0s) par entraînement sur L40S, soit ≈ 2,7 $ et 3,3 $ ; 10
  entraînements a0q et b0s ≈ 30 $, avant b3f et l'évaluation. Couper les époques : à évaluer, pas adopté (LeWM progresse
  encore à l'époque 35).
- Page SLD mise à jour (section « Les résultats, à leur place », 3 figures : carte des 24 cases, carte des 50 épisodes,
  courbes), republiée en version 17.

## 2026-11-17 — déroulé de J0 remesuré sur L40S (accord de Captain, 01 h 24 : « refait sur L40S […] tant que c'est 1 $ »)

But de Captain : mêmes résultats sur la même carte, et vérifier que l'outil corrigé rapatrie bien tout.
- `evaluate_j0.rollout` (`run_eval.py` seul, les deux points de J0) et `modal_train.py --rollout` (best.ckpt et
  config.yaml envoyés sous `rollout/`, 35 min au plus, sans réessai ; les sorties reviennent fichier par fichier). Test
  dans les deux sens (une version qui relance aussi la table 1 échoue).
- Lancé à 01 h 25 (nohup + caffeinate), fini à 01 h 49, ≈ 0,9 $ au plus. **Tout est revenu** : 9 fichiers par modèle,
  les mêmes que dans `results/` sauf les 3 de `dump_probe_fit_scatter.py`, pas relancé exprès ; `summary.json` pointe sur
  les vrais points ; sondes entraînées à neuf (aucune reprise de cache). Volume supprimé, aucune app.
- Résultats (`reports/j0_analyse.md`, point 17) : notre déroulé redonne celui du papier ; position latente informative
  (R² > 0,5) jusqu'à 76 pas pour LeHami, 65 pour LeWM ; l'impulsion de LeHami se perd dès 8 pas. Page : figure du déroulé.

## 2026-11-17 — fermer J0 : règles des trois mesures, écrites AVANT tout calcul (validation de Captain, 17/11)

Ordre validé par Captain : coût, géométrie, gramien et fidélité (sur le Mac), puis le devis, puis la clôture. Aucune de
ces mesures n'a encore été calculée sur un point de J0 quand ces lignes sont écrites. Points : `runs/modal/checkpoints/`
(best.ckpt de a0q et b0s). Jeu : `data/pendulum_swingup.h5` (celui de LeHami, dessiné avec L_max = 1,4 m : l'adaptateur
dessine comme ce jeu, contrôlé image par image), découpage du papier (`split_pendulum_swingup_episode_srnn_K80_val.15_seed42.json`).

- **Commun.** Les 2 000 instants de la tâche 7 (100 épisodes × 20 instants, graine 0) sont tirés parmi les **630
  épisodes d'entraînement** du découpage. Ils donnent σ et son plancher (règle de la tâche 7, inchangée) et la sonde non
  linéaire (règle de la tâche 7, inchangée), qui sert aux mesures 2 et 3. Erreur de la sonde rapportée sur ses 20 % tenus
  à l'écart.
- **Mesure 1, part des coordonnées plafonnées.** La règle de la tâche 7 s'applique telle quelle : part des coordonnées
  dont σ_i < σ_min, par bloc (q, p pour a0q ; z, Δz pour b0s). Plus de 25 % dans un bloc : la règle revient ici, datée,
  avant toute évaluation de J1.
- **Mesure 1 bis, poids de la vitesse dans le coût.** Pendule de 1 m et 1 kg, but = le clip immobile en haut
  (`goal()`), coût = le terme de but de J (σ et plancher du modèle). Erreur d'angle pure : clip immobile à θ = π ± δ,
  δ ∈ {0,05 ; 0,1 ; 0,2 ; 0,4} rad. Erreur de vitesse pure : les images du mouvement libre (couple nul, sans frottement)
  qui arrive à θ = π à la dernière image avec la vitesse ± ω, ω ∈ {0,25 ; 0,5 ; 1 ; 2} rad/s (simulé depuis (π, ∓ω) puis
  retourné dans le temps). Chaque coût est la moyenne des deux signes. **Lecture** : ρ = C_vitesse(0,5 rad/s) /
  C_angle(0,1 rad), les deux bords de la boîte de succès ; et la part du bloc vitesse (p ou Δz) dans C_vitesse(0,5).
  **Règle** : si ρ < 0,1 pour un modèle (une erreur de vitesse au bord de la boîte coûte moins du dixième d'une erreur
  d'angle au bord), ou si ρ(b0s) < 0,1 × ρ(a0q), le poids de la vitesse revient ici, daté, avant toute évaluation de J1,
  avec le poids w du bloc Δz qui donnerait à b0s le ρ de a0q ; il ne change pas en silence. Sinon il reste à 1.
- **Mesure 2, géométrie (erreur à un pas).** Les 135 épisodes de test, chaque instant t qui a son contexte et une image
  suivante. Un pas = une image, sous le vrai couple (a0q : `predictor` une fois ; b0s : `predict` avec les couples vrais
  de ses 3 instants). Deux erreurs : **latente**, (1/d) Σ_i ((ẑ_i − z_i) / max(σ_i, σ_min))² entre l'état prédit et l'état
  encodé depuis la vraie image suivante (a0q : (q, p) ; b0s : z), à l'échelle du coût ; **physique**, |angle| et |ω| entre
  la sonde lue sur l'état prédit et sur l'état encodé vrai (même sonde). Tranches : |ω| vrai à l'instant t, bords
  {0, 1, 2, 3, 5, ∞} rad/s ; θ ramené dans (−π, π], 8 secteurs de π/4 (0 = en bas). **Lecture** : R_ω = médiane de
  l'erreur latente dans la tranche |ω| ≥ 5 / médiane dans |ω| < 1, par modèle ; intervalle à 95 % par rééchantillonnage
  des épisodes (1 000 tirages, graine 0), ainsi que pour R_ω(a0q) / R_ω(b0s). **Règle** : la rivale « géométrie » est dite
  soutenue sur le pendule de J0 si l'intervalle de R_ω(a0q) / R_ω(b0s) est tout entier au-dessus de 1 ; affaiblie s'il est
  tout entier en dessous ou contient 1 (pas morte : elle se rejoue en J3). Soutenue, elle entre au plan d'analyse de J1
  (tout échec de LeHami se lit aussi par tranche de vitesse) ; elle ne change aucun réglage de J1. Par angle : rapport
  du secteur le pire au meilleur, descriptif. L'erreur physique est rapportée à côté, sans décider.
- **Mesure 3, gramien et fidélité.** Instruments de la tâche 7 tels quels (`metrics/sensitivity.py`, suites de couples
  de `scripts/task7_smoke.py` : plan nul, plan au hasard graine 0, plan optimal à H = 42), pendule 1 m 1 kg sans
  frottement, départ en bas au repos après 5 images libres, H ∈ {9, 21, 42, 81}. C'est un essai de l'instrument, pas un
  résultat de J1. **Règle de lisibilité** (si elle échoue, l'instrument revient ici avant J1) : la sonde lit l'angle à
  moins de 0,1 rad et ω à moins de 0,5 rad/s en moyenne sur sa part tenue à l'écart (sinon elle ne peut pas lire la
  boîte de succès) ; pour chaque H et chaque plan, W_H du modèle est fini et sa trace > 0. **Attendu écrit d'avance,
  qui ne décide rien** : l'impulsion de LeHami se perd dès 8 pas (déroulé du 17/11), donc son cosinus de fidélité
  médian devrait être plus bas pour les couples plus vieux que 8 images (âge ≥ 3 blocs) que pour les plus récents.
- **Tests dans les deux sens** pour chaque calcul nouveau (vraie version qui passe, version fausse exprès qui échoue,
  gardée dans la suite). Question ouverte, à Captain après les mesures 2 et 3 : allonger le déroulé supervisé (8 → 16 ou
  32 pas), « à évaluer », pas adopté.

## 2026-11-17 — fermer J0 : règle du devis, écrite AVANT tout chronométrage (essai L40S < 0,5 $, accord de Captain, 10 h 55)

- **Entraînements.** a0q et b0s : durées réelles de J0 sur L40S (120 s et 145 s par époque, 35 époques). b3f : une
  époque complète chronométrée sur L40S sur le jeu de J1 (`--bench`), × 35 époques, corrigée par le rapport réel /
  chronométré de b0s en J0 (145 / 137, même famille) ; le rapport de a0q (120 / 88) donne la borne pessimiste. Prix :
  2,27 $/h (L40S + 4 cœurs + 16 Go, tableau du 16/11), estimation et non facture.
- **Évaluation.** `run/devis.py` : une décision d'un planificateur = un nombre fixe de déroulés du modèle (réglages gelés
  de `planning/frozen.py`), 20 épisodes planifiés ensemble, 25 décisions par épisode à horizon qui raccourcit (forme
  « échéance »). Temps des primitives (déroulé avec et sans rétropropagation, pas de bloc de GRASP) chronométrés sur
  L40S pour a0q et b0s (points de J0) et b3f (point de l'époque chronométrée : même architecture), sur une grille de
  lignes et d'horizons, interpolés (linéaire en h, log-log en lignes). Le code de l'évaluation de J1 n'existe pas
  encore : ce temps ne compte pas son surcoût (simulateur, encodage, Python), d'où une marge de **+ 50 %** sur le total.
- **Conditions de J1** (protocole) : 15 modèles × 4 planificateurs (GD, CEM, GRASP au budget 1, CEM de LeHami) × 4
  horizons × 2 poids d'effort = 480 ; niveaux de budget ¼ et 4 : « au moins 120 » au protocole (trou : quels
  planificateurs et quels λ) ; on chiffre la fourchette 120 (GD seul, λ = 0,1) à 360 (GD, CEM, GRASP, λ = 0,1). Une
  graine de planificateur. **J2** (estimation seulement) : 62 entraînements au prix de b0s (les tailles × 2 et × 4 au
  prix × 1 : optimiste, noté) ; évaluation GD et CEM au budget 1, λ = 0,1, 4 forces × 4 horizons par modèle (lecture la
  plus large du protocole, notée).
- **Lecture.** Devis de J1 (entraînements + évaluation, marge comprise) comparé aux crédits Modal qui restent ce mois et
  au plafond de Captain (20 $ de location en plus des crédits, 50 $ si prometteur). Au-dessus : l'ordre de sacrifice du
  protocole s'applique, et la décision est à Captain. La seconde condition de la porte de J0 est remplie si le devis de
  J1 passe sous le plafond ; c'est Captain qui la déclare.
- **Essai GPU** : un seul lancement, 10 min au plus (≈ 0,38 $), sans réessai ; Modal vidé ensuite (Volume supprimé,
  aucune app).

## 2026-11-17 — devis : premier essai L40S (12 h 22), mémoire GPU dépassée

- Lancé à 12 h 22 (nohup + caffeinate), arrêté vers 12 h 29, ≈ 0,23 $. L'époque complète de b3f sur le jeu de J1 a
  tourné : **238,3 s** (b0s : 137 s chronométrées en J0). Puis le chronométrage des primitives a manqué de mémoire chez
  b0s (44 Go pleins, dans `predict` de LeWM) : un déroulé de 800 lignes sur 81 images avec rétropropagation ne tient
  pas sur la carte. La fonction n'a rien renvoyé ; le journal de b3f et son point ont été rapatriés du Volume
  (`runs/j0_devis/`), puis le Volume supprimé, aucune app de SLD en marche.
- **Constat pour J1** : le GD au budget 4 (40 départs × 20 épisodes = 800 lignes) à H = 81 ne tient pas en un lot pour
  LeWM ; l'évaluation de J1 devra découper ses lots (par épisodes). Le temps ne change presque pas (débit déjà saturé).
- Corrigé (tests dans les deux sens) : une case qui dépasse la mémoire est notée et la grille continue ; les temps de
  chaque modèle sont écrits sur le Volume au fur et à mesure et relus si la fonction échoue ; le second lancement ne
  refait pas l'époque (point de b3f renvoyé). **La règle disait « un seul lancement, sans réessai »** : un second
  lancement (5 min au plus, ≈ 0,19 $, total < 0,5 $) attend l'accord de Captain.

## 2026-11-17 — devis : second essai L40S (12 h 41, accord de Captain : « oui vas y relance »)

- Chronométrage seul, 83 s de calcul, ≈ 0,11 $ (deux essais : ≈ 0,34 $, estimation). Une case dépassée en mémoire,
  notée et sautée comme prévu : (800 lignes, 81 images, rétropropagation) pour b0s et b3f. Volume supprimé, aucune app.
- Résultats (`reports/j0_cloture.md`, constats 10 à 14) : J1 sur Modal L40S, entraînements 57 $ (65 $ pessimiste),
  évaluation 39 à 50 $ (marge + 50 % comprise), total **96 à 115 $** ; J2 environ 229 $. Le CEM de référence de LeHami
  fait 67 % de l'évaluation ; b3f 49 % des entraînements. Sur RTX 4090 RunPod, 14 à 17 $ si elle va aussi vite qu'une
  L40S (non mesuré).
- **Lecture de la règle** : le devis de J1 dépasse les crédits restants (≈ 18,8 $) et le plafond (20 $) ; l'ordre de
  sacrifice ne suffit pas (il protège J1). La seconde condition de la porte de J0 n'est pas remplie ; la porte reste
  ouverte, la décision (machine de J1, réductions) est à Captain.

## 2026-11-17 — sonde non linéaire refaite : règle écrite AVANT tout calcul (Captain, 13 h 24 : « refait la sonde correctement »)

Raison : la règle de lisibilité du 17/11 échoue pour a0q (ω lu à 0,66 rad/s près, seuil 0,5). La sonde sert au gramien,
à la fidélité et à l'erreur physique à un pas, jamais à planifier ni à juger le succès.

- **Même procédure pour tous les modèles** (a0q et b0s maintenant, b0s, b3f et a0q en J1) : on ne règle pas la sonde
  d'un seul modèle, sinon la comparaison des jumeaux n'est plus égale.
- **Données.** Apprentissage : tous les instants utilisables de 250 épisodes d'entraînement du découpage (graine 0,
  ≈ 19 000 instants). Mesure de l'erreur : tous les instants des 135 épisodes de **validation** du découpage, des épisodes
  jamais vus (l'ancienne sonde mesurait sur 20 % d'instants tirés au hasard, voisins d'instants d'apprentissage).
- **Entraînement.** Mêmes sorties (sin θ, cos θ, ω/ω₀), même perte, Adam, pas 3·10⁻³ décroissant en cosinus jusqu'à 0,
  10 000 pas sur le lot entier, graine 0. Deux architectures, essayées dans cet ordre et arrêtées à la première lisible
  pour les deux modèles : **A** = 2 couches cachées de 128 (tanh), l'architecture de la tâche 7 ; **B** = 3 couches de
  256 (tanh). Tanh gardé : la sonde doit rester lisse, le gramien la dérive.
- **Lisibilité** (règle du 17/11, inchangée) : angle < 0,1 rad et ω < 0,5 rad/s en erreur absolue moyenne, sur la
  validation, pour chaque modèle. Si ni A ni B ne passe pour un modèle, l'instrument revient à Captain avec les
  chiffres ; on ne cherche pas d'autre réglage sans le dire.
- **Ensuite** : la mesure 3 (gramien, fidélité) et l'erreur physique à un pas de la mesure 2 sont recalculées avec la
  sonde retenue, à côté des anciens chiffres ; le verdict de la mesure 2 (erreur latente) ne dépend pas de la sonde.

## 2026-11-17 — sonde refaite : résultat (13 h 42)

- Architecture A lisible pour les deux modèles (B pas essayée) : a0q angle 0,025 rad, ω 0,33 rad/s ; b0s 0,012 rad,
  0,20 rad/s, sur les 135 épisodes de validation. ≈ 5,5 min d'entraînement par sonde sur le Mac.
- Mesure 3 refaite (`runs/j0_close/probe.json`, `reports/j0_cloture.md` constats 15 à 17) : la fidélité de LeHami est
  bonne sur les plans nul et au hasard jusqu'à H = 42 (cos 0,95 à 1,00) ; sur le plan optimal à H = 42, cos médian
  −0,95 (avant −0,66) ; gramien de LeHami à H = 81 sous l'oracle (0,47 plan nul). LeWM : cos 0,95 à 1,00 partout.
- Cette sonde (procédure A) est l'instrument de J1, pour les trois modèles.

## 2026-11-17 — fermer J0 : réponses de Captain (14 h 10) et deux dernières vérifications, règles écrites AVANT calcul

- **Déroulé supervisé 8 → 16/32** : non pour J1 (réponse de Captain : « oui on peut faire ça » à la reco). Les réglages du
  papier restent ; l'idée reste « à évaluer » si J1 montre un échec du gradient sur LeHami.
- **Au plan d'analyse de J1** (Captain : « oui pour tout le reste ») : (a) fidélité de LeHami le long du plan optimal
  (cos −0,95 en J0, une graine) remesurée sur 5 graines × 20 départs et lue à côté des succès du gradient ; (b) rapport
  de trace du gramien à H = 81 (0,47 pour LeHami, 1,4 pour LeWM en J0) sur les mêmes graines.
- **Vérification 4, la vitesse au pixel.** Pour le jeu de J0 (L = 1 m, L_max = 1,4) et celui de J1 (L = 1, L_max = 1) :
  clips du mouvement libre qui passent par le haut, |ω| ∈ {0,25 ; 0,5 ; 1} rad/s, 200 phases d'arrivée régulières dans
  |θ − π| < 0,1 rad ; on compte la part des paires d'images successives identiques au pixel près. **Lecture** : si plus
  de 10 % des paires sont identiques à 0,5 rad/s sur le jeu de J1, c'est noté comme limite connue de J1 (le seuil de
  « tenu » ne change pas : c'est celui de LeHami).
- **Vérification 5, l'hypothèse de la demi-période.** Plan optimal à H = 42 (le même que la mesure 3), départ en bas,
  sonde refaite (procédure A, rechargée à l'identique, graine 0). On lit l'angle prédit par chaque modèle à chaque
  image et on le compare au vrai. **Lecture** : l'hypothèse est soutenue si l'écart d'angle de LeHami (ramené dans
  (−π, π]) dépasse π/2 avant H alors que celui de LeWM reste sous π/4 ; sinon elle n'est pas soutenue et la cause du
  cosinus −0,95 reste ouverte (au plan de J1). Descriptif, une graine.

## 2026-11-17 — fermer J0 : résultats des deux dernières vérifications (14 h 33)

- **Vitesse au pixel** (`runs/j0_close/finish.json`) : paires d'images identiques à 0,5 rad/s près du haut : 7,5 % sur
  le jeu de J0, **0 % sur celui de J1** (sous le seuil de 10 %) ; à 0,25 rad/s : 55 % et 35 %. Pas de limite connue
  à noter pour J1 au seuil de « tenu ».
- **Demi-période** : selon la règle, **soutenue** (écart max de LeHami 3,08 rad, au-dessus de π/2 à l'image 40 sur 42 ;
  LeWM 0,46 rad). Lecture honnête : LeHami suit la vraie trajectoire à moins de 0,15 rad pendant 34 images, puis rate
  la dernière montée (angle prédit 1,02 rad contre 2,9 vrai à l'image 40 ; à l'image 42, −0,04 contre 3,04 : le modèle voit le pendule retomber) : ce n'est pas une dérive de phase lente,
  c'est la montée finale vers le haut que son modèle ne porte pas. Cohérent avec son erreur à un pas dix fois plus
  grande en haut. Au plan d'analyse de J1, avec la fidélité sur le plan optimal.
- Sondes (procédure A) sauvegardées : `runs/j0_close/probe_a0q.pt`, `probe_b0s.pt` (mêmes erreurs qu'à 13 h 42 : refit
  déterministe).

## 2026-11-17 — banc « plusieurs entraînements par carte » : règle écrite AVANT le lancement (Captain, 15 h 26 : « oui tu peux lancer le banc sur modal »)

- **Quoi** : `modal_train.py --bench-k b3f:1,2,4,6` ; L40S, 16 cœurs, 32 Go ; k entraînements de b3f côte à côte
  (graines 100+, réglages du papier inchangés, lot de 32), 200 pas chacun ; 10 min au plus (≈ 0,5 $ au plus), pas de
  réessai, Modal vidé ensuite.
- **Lecture** : vitesse d'un entraînement = dernier « it/s » de LeHami ; f(k) = somme des vitesses à k ÷ vitesse à
  k = 1. On retient le plus grand k dont la vitesse totale dépasse d'au moins 10 % celle du k mesuré juste avant. Mémoire
  d'un entraînement ≈ mémoire GPU maximale à k = 1. Le devis de J1 sur une carte se divise par f(k retenu).
- **Limite connue** : 16 cœurs pour k = 6 × (1 + 3 processus de données) = 24 processus : si f plafonne, ce peut être le
  processeur et non le GPU ; l'occupation du GPU (nvidia-smi) est rapportée pour le dire.

## 2026-11-17 — banc « plusieurs entraînements par carte » : résultat (L40S, 16 cœurs)

- Premier lancement (15 h 27, `modal run` non détaché) : k = 1, 2, 4 mesurés et écrits sur le Volume, k = 6 coupé par le
  redémarrage du Mac (app arrêtée à 15 h 32). Second lancement **détaché** (15 h 37, `modal run --detach`, accord de
  Captain : « lance le mais bien en détaché ») : k = 6. Volume supprimé, aucune app. ≈ 0,44 $ pour les deux (estimation).
- Vitesse totale (pas/s) : k = 1 : 10,1 (GPU occupé à 31 %, 1,7 Go) ; k = 2 : 18,9 (85 %, 3,5 Go) ; k = 4 : 26,4 (89 %,
  7,0 Go) ; k = 6 : 25,2 (94 %, 10,4 Go). **Règle : k = 4 retenu** (+ 40 % sur k = 2 ; k = 6 n'ajoute rien), **f = 2,61**.
- Constat imprévu : seul sur 16 cœurs, b3f fait 10,1 pas/s, contre ≈ 6 sur les 4 cœurs des entraînements de J0 : ceux-ci
  manquaient de processeur. Pas utilisé dans le devis (règle : f seul).
- Devis de J1, entraînements ÷ 2,61 (évaluation inchangée : son rangement n'est pas mesuré) : Modal (16 cœurs, 2,96 $/h)
  67 à 82 $ ; RunPod L40S 21 à 26 $ ; RTX 4090 RunPod 9 à 11 $ si aussi rapide (non mesuré). L'évaluation pèse
  maintenant plus que les entraînements.
- Données : `runs/j0_devis/bench_k_all.json`.

## 2026-11-17 — essai de vitesse RTX 4090 sur RunPod : règle écrite AVANT le lancement (Captain, 19 h 29 : « c'est toi qui va lancer le test et tu le surveille » ; seuil de coupure 20× confirmé)

- **Quoi** : `scripts/runpod_run.py go --bench b3f:1,2,4:200 --hours 0.3` ; RTX 4090 Community (≥ 16 vCPU, ≥ 48 Go),
  même banc que sur Modal (`run/bench.py` : k entraînements de b3f côte à côte, graines 100+, 200 pas chacun).
  Plafond ≈ 0,36 $ (minuteur du pod : 0,3 h + 0,75 h). Pas de réessai sans Captain. `check` après : 0 pod.
- **Lecture** : même règle que le banc L40S (entrée de 15 h 26) : k retenu = le plus grand k dont la vitesse totale
  dépasse d'au moins 10 % celle du k mesuré juste avant ; f = vitesse totale à k retenu ÷ vitesse à k = 1.
- **Devis** : temps d'entraînement de J1 sur 4090 = temps sur L40S × (vitesse totale L40S à k = 4 ÷ vitesse totale 4090
  à k retenu), au prix lu au lancement. L'évaluation n'est pas mesurée ici : elle reste à l'estimation du dossier.
- **Si l'essai échoue** (paquet jamais reçu, pod arrêté) : on ne relance pas ; on rapporte la cause et le coût réel.
- **19 h 36, avenant (accord de Captain : « ok vas y »)** : aucune 4090 n'est proposée par RunPod (ni Community ni
  Secure). Même essai, même règle de lecture, sur **RTX 3090 Community (0,22 $/h, plafond ≈ 0,25 $)**. Le devis de J1 sur
  3090 se calcule comme écrit plus haut pour la 4090. L'attente de la 4090 est suspendue pendant l'essai.
- **19 h 37, premier essai 3090 avorté avant toute mesure** : pod créé (w504chf3qzp2cb) mais le paquet de code ne
  pouvait pas l'atteindre. runpodctl 3.1.1 ajoute au code choisi un numéro de relais tiré au hasard (« sld-…-7 »), et le
  destinataire doit avoir ce code complet. Pod supprimé à la main au bout d'environ 2 min (≈ 0,01 $), `check` : 0 pod.
  Corrigé : le lanceur passe au pod le code complet affiché par `send` ; le Mac essaie les numéros 0 à 31 pour les
  résultats (un mauvais numéro échoue tout de suite) ; le pod installe le même runpodctl 3.1.1 (somme sha256 vérifiée).
  Tests dans les deux sens (`test_runpod.py`) et échange vérifié de bout en bout sur le Mac. Selon la règle, pas de
  relance sans Captain.
- **19 h 41** : Captain : « oui relance ». Relance sur 3090, mêmes réglages.
- **19 h 41** : plus d'hôte 3090 à 16 cœurs et 48 Go. Mémoire demandée ramenée à 32 Go (option `--ram`, le banc
  Modal tenait k = 6 dans 32 Go) ; boucle gratuite 4090 puis 3090 (`runs/runpod/wait_gpu.sh`) : **4090 obtenue**
  (pod qqy3grjw39hiow). C'est donc l'essai 4090 prévu à l'origine, règle inchangée.
- **19 h 43, essai 4090 avorté avant toute mesure** (pod qqy3grjw39hiow : 28 vCPU, 100 Go, 0,34 $/h) : le Mac a reçu
  « croc: send: cipher: message authentication failed ». Cause probable (journaux du pod illisibles : la clé n'a pas
  ce droit) : le `runpodctl` de l'image, plus ancien, a reçu le code « phrase-6 » et le lit autrement que la 3.1.1.
  Pod supprimé à la main après ≈ 2 min (≈ 0,01 $), `check` : 0 pod. Corrigé : le pod télécharge la 3.1.1 avec Python
  (somme sha256 vérifiée, sinon il s'arrête) et l'appelle par son chemin exact partout (`RUNPODCTL`) ; arrêt de secours
  par l'API avec la clé du pod. Téléchargement et vérification testés dans les deux sens sur le Mac.
- **19 h 56** : Captain : « oui vas y relance les test correctement ». Nouvelle clé (droit de lire les journaux). Relance par `wait_gpu.sh` (4090 d'abord, 3090 sinon).
- **20 h 01, avenant (Captain signale une 3090 Community libre : 8 vCPU, 30 Go, 0,22 $/h)** : essai sur cet hôte
  (`--vcpu 8 --ram 30`). Lecture : k = 4 fait 16 processus pour 8 cœurs, donc le plafond mesuré sera celui du
  processeur, pas de la carte ; on le dit tel quel. Le devis compare le coût par pas (vitesse totale ÷ prix) au k retenu
  par la règle ; un J1 sur cette machine serait fait avec ce même k.
- **20 h 05, trou comblé avant toute relance (question de Captain sur CUDA)** : `uv.lock` installe torch 2.15.0 pour
  CUDA 13.2 ; le pilote de l'hôte doit accepter CUDA 13. Le lanceur demande maintenant `gpu.minCudaVersion = "13.0"`
  (champ de l'API v2, docs.runpod.io « Create a pod » ; un runtime 13.x tourne sur tout pilote 13.0+). Test dans les deux
  sens (`test_runpod.py`). Catalogue à 20 h 05 : 3090 dispo en 12.4 et 13.0 ; 4090 : aucune ; 5090 et L40S : 13.2.
  L'essai 4090 de 19 h 43 a pu tomber sur un vieux pilote : on ne le saura pas.
- **20 h 08, comparaison de cartes (Captain : « lance un essai si tu peux sur 3090 et 4090 voir même 5090 pour
  comparer »)** : même banc (b3f, k = 1, 2, 4, 200 pas) sur 3090, puis 5090, puis 4090, un pod à la fois
  (`runs/runpod/compare.sh`) : 16 vCPU / 32 Go si un hôte les a, sinon 8 vCPU / 30 Go ; filtre CUDA ≥ 13.0. Plafonds :
  3090 ≈ 0,23 $, 5090 ≈ 0,72 $, 4090 ≈ 0,36 $. Si un pod est créé sans que les résultats reviennent, la suite s'arrête.
  Lecture par carte : règle du k (+10 %) et coût par million de pas = prix horaire ÷ (vitesse totale × 3600) × 10⁶,
  avec le nombre de cœurs de l'hôte écrit à côté (à 8 cœurs, k = 4 est limité par le processeur).
- **20 h 44, troisième échec, cause trouvée** : pod 3090 (16 vCPU, 62 Go) créé à 20 h 43, supprimé à 20 h 44 avant
  d'avoir démarré son conteneur (≈ 0,005 $). Même erreur, alors que le pod n'écoutait pas encore : c'était le Mac
  lui-même. croc choisit sa « salle » de relais d'après les premiers caractères du code ; tous nos codes commençaient
  par « sld- », et la boucle du Mac qui attend les résultats (numéros 0 à 31) entrait dans la salle du paquet en cours
  d'envoi et le cassait. Reproduit sur le Mac (même préfixe : « message authentication failed » ; préfixes différents :
  l'envoi survit). Explique aussi l'échec 4090 de 19 h 43. Corrigé : codes entièrement aléatoires ; le Mac n'écoute les
  résultats qu'une fois le paquet livré, et supprime le pod si le paquet n'est pas passé. Test dans les deux sens.

## 2026-11-17 — essai de vitesse RTX 3090 (RunPod Community) : résultat

- Pod g6x99bh8fxlf45 : RTX 3090, **16 vCPU**, 62 Go, 0,22 $/h, pilote CUDA ≥ 13.0. Créé 20 h 49, paquet livré 20 h 50,
  banc 21 h 36 → 21 h 38, résultats reçus 21 h 39, pod supprimé par lui-même. ≈ 50 min, ≈ 0,18 $.
- **Installation ≈ 46 min** (entre la livraison du paquet et le premier entraînement : `uv sync` de torch 2.15 + CUDA 13
  sur cet hôte). Imprévu ; à payer une fois par pod. Piste pour J1 : image ou volume avec l'environnement déjà installé.
- Banc (b3f, 200 pas, bf16) : k = 1 : 8,5 pas/s (GPU 36 %, 1,5 Go) ; k = 2 : 15,0 (84 %, 3,1 Go) ; k = 4 : 20,4 (94 %,
  6,2 Go). **Règle : k = 4 retenu** (+ 36 % sur k = 2), f = 2,40. Carte saturée à k = 4 (94 %).
- Coût par million de pas à k = 4 : **3090 3,0 $** ; L40S RunPod (26,4 pas/s, 0,79 $/h) 8,3 $ ; L40S Modal 16 cœurs
  (2,96 $/h) 31 $.
- Devis des entraînements de J1 (règle de 20 h 08) : 9,6 h de L40S à k = 4 → × 26,4 / 20,4 = 12,4 h de 3090, **≈ 2,7 $**
  (+ ≈ 0,2 $ d'installation par pod). L'évaluation n'est pas mesurée sur 3090 ; si elle ralentit comme les
  entraînements (× 1,3) à × 2,6 (rapport des puissances de calcul brutes, hypothèse), 22 à 57 h, 4,9 à 12,6 $, et ses
  lots de GD doivent être découpés pour 24 Go. **J1 sur 3090 ≈ 8 à 16 $** (Modal 67–82 $, RunPod L40S 21–26 $).
- Données : `runs/runpod/20261117_204956/` (bench.json, journaux du banc).
- **5090 / 4090** : aucune 5090 placée (21 h 40 → 22 h 25). Une 4090 (14 vCPU, 30 Go) placée à 21 h 52 est restée
  « initializing / awaiting_container » 33 min (image jamais démarrée sur cet hôte) : supprimée à 22 h 25, boucle
  arrêtée (soirée : rien de long sans Captain). **4090 et 5090 non mesurées.**
- **Facturation RunPod réelle du 17/11** (`runpodctl billing pods`) : 0,163 $ (3090 mesurée 0,149 $ ; trois pods
  avortés 0,014 $ ; la 4090 bloquée n'apparaît pas). Crédit restant ≈ 9,84 $.
- **Correction (22 h 30, Captain : solde RunPod 9,62 $)** : dépense réelle ≈ 0,38 $, pas 0,16 $. La facturation par
  pod montre maintenant 0,182 $ (3090 : 0,168 $) ; l'écart restant (≈ 0,20 $) correspond à la 4090 bloquée 33 min
  (0,34 $/h × 0,55 h ≈ 0,19 $), qui n'apparaît pas encore dans `billing pods` : un pod qui ne démarre pas **est facturé**.
  Corrigé : le lanceur supprime un pod dont le conteneur ne tourne pas 20 min après sa création (test dans les deux
  sens). Veille de nuit sur la 4090 (`runs/runpod/wait_4090.sh`, demande de Captain) : arrêt au premier résultat, après
  2 pods sans résultat, ou au bout de 12 h. V100 écartée : torch 2.15 ne prend plus en charge Volta (sm_70) en CUDA 13.
- **22 h 36** : Captain : « non laisse juste la 4090 » ; pas de comparaison des autres cartes, seule la veille 4090 continue.
- **22 h 40, installation de 46 min : on mesure avant de choisir** (question de Captain sur une image préchargée).
  Le script de démarrage du pod note l'heure de chaque étape (paquet reçu, uv prêt, `uv sync` = téléchargement +
  installation, compilation du bytecode à part, début du banc) et garde tout ce qu'il affiche (`boot.log`) ; les deux
  fichiers reviennent dans l'archive des résultats (test dans les deux sens). Le prochain pod (veille 4090) dira où
  passe le temps. Pistes ensuite : image Docker avec l'environnement déjà installé (registre : compte de Captain),
  volume réseau (Secure seulement), ou simple réglage si c'est la compilation.
- **22 h 38 → 22 h 50, 4090 obtenue (tyvstff20kb3cb, 8 vCPU demandés) mais hôte défectueux** : paquet livré, installation
  ≈ 10 min seulement (contre 46 sur l'hôte 3090 : la durée dépend de l'hôte), puis les 7 entraînements du banc échouent
  en 10 s : « RuntimeError: CUDA unknown error » à l'initialisation de CUDA (nvidia-smi voyait pourtant la carte, 24 Go).
  Défaut de l'hôte, pas de notre code (le même paquet tourne sur la 3090). Pod supprimé par lui-même, ≈ 0,07 $. La
  veille prenait tout résultat reçu pour un succès : corrigé, un banc sans vitesse compte comme un pod raté (2 au plus).
  Veille relancée (demande de Captain : faire le test 4090).
- **23 h 00, contrôle de l'hôte avant l'installation** (Captain : « vérifier ça avant de passer du temps à prendre un
  pod »). Le pod interroge d'abord le pilote (libcuda, sans torch) : version CUDA du pilote ≥ 13, puis contexte et petite
  allocation sur la carte ; sinon il se supprime aussitôt, et le Mac, qui le voit disparaître, passe à l'hôte suivant.
  Rien ne prouve que RunPod respecte `minCudaVersion` : à 20 h 05 et 22 h 30, le catalogue n'avait aucune 4090 en
  CUDA 13, et une 4090 a quand même été attribuée ; la cause de « CUDA unknown error » (vieux pilote ou carte en mauvais
  état) reste inconnue. Test avec un faux libcuda (pilote 13.2 accepté ; 12.8, erreur 999, contexte ou allocation
  refusés), qui échoue sur deux versions cassées exprès (plancher 12, allocation ignorée). Veille 4090 relancée.
- **23 h 05, facturation relue (correction de la correction)** : la 4090 bloquée (tlj8vnf78x7ahw) apparaît maintenant :
  **0,0406 $**, pas ≈ 0,19 $ (mon calcul de 22 h 30 était une déduction fausse). Total affiché par pod : 0,2395 $ (3090
  mesurée 0,1848 $), la 4090 défectueuse de 22 h 38 pas encore affichée. Le solde de 9,62 $ vu par Captain ne
  s'explique pas entièrement par ces lignes (facturation en retard ou montant réservé : inconnu). Dossier pour le support
  RunPod : `runs/runpod/incidents/` (deux pods à réclamer). Désormais chaque pod garde `pod_snapshots.jsonl` et
  `launcher.log`, et la veille ajoute chaque tentative à `runs/runpod/launch_history.log`.

## 2026-11-18 — essai Vast « entraînement + planificateurs », règle écrite AVANT (feu vert de Captain, 10 h 37 et 10 h 42)

But : remplacer l'évaluation de J1 « 2 à 14 $ » par un chiffre mesuré, et choisir la carte (5070 Ti et/ou 5090).
Sur chaque carte, une instance : banc b3f k = 6 (300 pas), puis `run/devis_k.py` (grille de J0 sur les points a0q,
b0s, b3f ; k = 1 puis k = 4 processus côte à côte ; reps = 2) et une empreinte par modèle (coût de 64 suites
d'actions fixes, graine 0, H = 42, son gradient, l'ordre des suites). Plafond : 0,30 $ pour les deux essais.
Règles de lecture :
1. Devis de l'évaluation sur une carte = heures L40S de J0 (devis.json) × (temps de la grille sur la carte / temps sur
   L40S, cases communes) ÷ f, f = facteur `devis_k.factor` à k = 4 (k = 1 si f < 1,2).
2. Changer de carte entre entraînement et évaluation est accepté si, pour les 3 modèles, l'empreinte de la carte
   d'entraînement et celle de la carte d'évaluation gardent la même meilleure suite et les mêmes 8 élites, avec un
   écart relatif de coût ≤ 1e-2. Référence du Mac (CPU contre MPS, `runs/vast/devis_fingerprint_mac.json`) :
   écart max 1,9e-3 (b0s), mêmes choix pour les 3 modèles. Sinon : entraîner et évaluer sur la même carte.
3. Une case qui manque de mémoire est notée, pas comptée ; si plus d'un tiers des cases de CEM LeHami manquent sur
   une carte, cette carte n'est pas retenue pour l'évaluation.

### Résultats (18/11, 12 h 30 ; ≈ 0,21 $, estimation : le solde Vast n'est pas lisible avec la clé)
- 5070 Ti Iowa (Ryzen 8945HS) : SSH « Permission denied » 5 min, détruite (≈ 0,03 $). Lanceur : `--skip-offer`, et
  `--ignore-instance` (l'instance M2 de CTE bloquait le lancement et la réconciliation).
- 5090 Corée (Ryzen 7800X3D), chronométrage seul, 9 min : grille 0,78 × L40S (73 cases communes) ; f(k = 4) = 1,06,
  GPU à 100 % → règle 1 : f = 1. Pire case : 1 (k = 1) à 3 (k = 4) cases GD de 800 lignes sans mémoire.
- 5070 Ti Washington (Ryzen 5900XT) : banc b3f k = 6 26,5 pas/s (comme le 18/11 matin) ; grille 1,62 × L40S
  (71 cases ; GD 800 lignes à H = 42 sans mémoire pour b0s et b3f) ; f(k = 4) = 1,06 → f = 1.
- Règle 2 : 5070 Ti contre 5090, mêmes meilleure suite et 8 élites pour a0q, b0s, b3f ; écart de coût max 2,6e-4
  (b0s) → **changement de carte accepté**. (Carte contre CPU du Mac : b0s 5 % de coût, mêmes choix ; le TF32 des
  convolutions cuDNN est le suspect, non démontré.) Règle 3 : aucune case de CEM LeHami ne manque.
- Devis J1 : entraînements 5070 Ti ≈ 2–3 $ (≈ 10 h) ; évaluation 5090 13–17 h ≈ 7–11 $, ou 5070 Ti 28–36 h ≈ 6–10 $.
  **J1 ≈ 8 à 14 $.** L'évaluation de J1 elle-même n'existe pas encore pour Vast (à écrire).

## 2026-11-18 — J1 sur plusieurs cartes : règles de coupure et de garde écrites AVANT tout lancement

Accord de Captain (11 h 51) : entraînements sur 3 cartes 5070 Ti (5 runs chacune), évaluation sur 4 cartes 5090,
**budget de J1 : 15 $** (crédit Vast 25 $). Le lancement et la veille se font dans un fil dédié.
Coupures automatiques (calculées sur le Mac à chaque passe, exécutées par un fichier KILL_<run> sur la carte) :
- R1 (coupe) : perte de validation non finie, ou > 20 × la meilleure après 3 époques (règle du 17/11, confirmée).
- R2 (coupe) : run aberrant parmi les graines du même bras : sur ses 3 dernières époques (toutes ≥ 5), au moins 3 autres
  graines ont atteint l'époque et sa perte de validation y dépasse 3 × leur médiane.
- R3 (alerte seulement, jamais de coupure) : meilleure perte de validation inchangée depuis 10 époques. Les 35 époques
  de LeHami restent la règle : on ne coupe pas un run lent, on le signale.
- Une graine coupée n'est pas remplacée automatiquement : les 5 graines de J1 sont protégées par le protocole, la
  relance (même graine ou diagnostic) revient à Captain.
- Pas de comparaison à la courbe de J0 : J0 apprenait un autre jeu (balancier de LeHami), ses pertes ne se comparent
  pas à celles du pendule faible. La référence est la médiane des autres graines du même bras.
Gardes : carte sans progrès de journal depuis 20 min → alerte ; dépense estimée (prix × heures de chaque instance)
≥ budget de la phase → STOP_ALL sur toutes les cartes (les résultats déjà faits sont rapatriés). Budgets de phase :
entraînements 5 $, évaluation 10 $.
Évaluation (`run/eval_j1.py`) : 480 conditions (3 bras × 5 graines × GD, CEM au même budget, CEM de LeHami, GRASP ×
H 9/21/42/81 × λ 0/0,1) + 120 de niveaux de budget (¼ et 4, GD et CEM, H 42 et 81, **λ = 0,1 seul** : trou du
protocole, les réglages ont été gelés à λ = 0,1 ; question posée à Captain). σ de chaque modèle : 2 000 instants
d'entraînement (règle de la tâche 7, jeu J1). Une graine de planificateur (0). Planchers et oracle : sur le Mac.
Contrôle : la boucle, appliquée à l'oracle, refait `closed_loop.run` à l'identique (GD, CEM, GRASP).
- **Décision de Captain (18/11, 13 h 55)** : niveaux de budget ¼ et 4 évalués à λ = 0,1 seul (120 conditions), selon la
  recommandation. Le trou est fermé.
- Essai à blanc (18/11) : entraînements sur 2 cartes (0,07 $) ; trois défauts corrigés : la validation de contrôle
  (modèle non entraîné, perte la plus basse) servait de référence à R1 → retirée partout (`trained_val_losses`) ;
  instance autodétruite comptée en échec ; deux cartes sur la même offre. Évaluation sur 5090 : le jeu de données
  n'était pas au bon endroit (déplacé par vast_boot.sh) → corrigé, l'alerte « traceback » du tableau l'a vu en 2 min.
- Essai de l'évaluation sur 5090 (18/11, 14 h 30–15 h 05, ≈ 0,25 $, points d'essai de 4 petites époques) : CEM de
  LeHami H = 81 sur b3f 515 s (devis ≈ 490 s) ; GD budget 4 : 800 lignes manquent de mémoire même sur 32 Go (cuBLAS
  ALLOC_FAILED, non attrapé) → découpage fixe de 5 épisodes pour GD budget 4 à H ≥ 42, le même pour les trois modèles
  (`chunk_for`), erreurs cuBLAS/cuDNN reconnues, une condition en échec n'arrête plus les autres (ligne FAILED, alerte
  du tableau). Refait : GD budget 4 H 42/81 sur b3f et a0q, 4/4 conditions, b3f H 81 en 183 s. **Évaluation validée.**

## 2026-11-18 — analyse de J1 : règles de lecture écrites AVANT de regarder les chiffres (fil d'analyse, 22 h)

Au moment d'écrire ces lignes, seuls des comptes ont été vérifiés : 600 conditions rassemblées des 4 cartes dans
`runs/j1_eval/eval_j1/` (40 par modèle, aucun doublon, aucun « FAILED » dans les 4 `eval.log`, découpage de 5 sur les 30
conditions GD budget 4 à H ≥ 42 et nulle part ailleurs), et les 15 points vont bien à 35 époques (carte 2 relancée à la
main : `metrics.csv` de ses 5 runs jusqu'à l'époque d'indice 34 ; `best.ckpt` = meilleure validation, époques 29 à 34).
Une seule ligne de résultat a été vue en vérifiant le format (b3f graine 0, GD H = 9, λ = 0 : 0 levé). Aucun autre
compte de succès n'a été lu. Statistiques partout : valeur de chaque graine, moyenne et intervalle de Student à 95 % sur
les différences appariées par graine (t = 2,776 à 4 degrés), aucun test présenté comme décisif.

- **R0, mesures par épisode.** `metrics.episode.measure` sur chaque épisode (S depuis la première décision, 150 images) :
  levé, tenu, temps d'arrivée, effort jusqu'à la boîte, part de puissance positive, demi-oscillations, mode d'échec,
  part de l'énergie du sommet.
- **R1, porte de J1.** Grille principale (480 : GD, CEM au même budget, CEM de LeHami, GRASP au budget de base ;
  H 9/21/42/81 ; λ 0/0,1). Pour chaque condition, moyenne sur les 5 graines du nombre d'épisodes « tenus » sur 20. La
  porte est franchie si au moins un couple (bras appris × planificateur) a une condition à 5 ou plus. On rapporte aussi
  le nombre de graines à 5 ou plus seules, et que le maximum sur 8 conditions par couple est un choix optimiste. Les
  niveaux de budget ¼ et 4 sont rapportés à côté ; s'ils sont les seuls à passer 5, c'est noté et la question revient à
  Captain. La porte est un seuil de pilotage : le passage à J2 reste la décision de Captain.
- **R2, planchers.** Couple nul et couples au hasard uniformes par blocs (fonction `floors` de la tâche 6, graine 2,
  plus 10 tirages au hasard, graines 2 à 11, en moyenne), mêmes 20 départs et mêmes 5 images libres. Ils ne dépendent ni
  du modèle, ni du planificateur, ni de H, ni de λ : la même valeur vaut pour chaque condition.
- **R3, oracle.** Les 40 conditions par la même boucle (`eval_j1.run_chunked` avec `OracleWorld`, mêmes découpages),
  sur le Mac. Plafond rapporté à côté, jamais un résultat.
- **R4, affirmation 1.** Niveau « tenu », H = 81, budget de base, λ = 0,1. Le λ du chiffre de tête n'est pas écrit
  au protocole : **réglé par précédent** (tous les réglages gelés aux tâches 6 à 9 l'ont été à λ = 0,1, et la décision
  de Captain du 18/11, 13 h 55, met les niveaux de budget à λ = 0,1) ; λ = 0 est rapporté à côté. Pour la graine s :
  D_s = [tenu(a0q_s, GD) − tenu(b0s_s, GD)] − [tenu(a0q_s, CEM) − tenu(b0s_s, CEM)]. À côté : l'écart sous GD seul et
  sous CEM seul, aux 4 horizons (rivale « le court suffit » : écart sous GD déjà présent à 9 ou 21), sous GRASP (rivale
  « relaxation ») et sous le CEM de LeHami ; b3f à la place de b0s ; le niveau « levé ». Lecture écrite d'avance, qui ne
  fait pas verdict : « favorable à la mémoire » si l'intervalle de D à 81 est tout entier au-dessus de 0 ; « précision
  longue » si l'intervalle de l'écart sous CEM est tout entier au-dessus de 0 et celui de D contient 0 ; « le court
  suffit » si l'intervalle de l'écart sous GD à 9 ou à 21 est tout entier au-dessus de 0. **Non lisible** si les 20
  cases (2 bras × 2 planificateurs × 5 graines) à H = 81, λ = 0,1 ne tiennent aucun épisode.
- **R5, affirmation 2.** H = 42, GD, budget de base, λ = 0,1. Pour la graine s, les départs levés par a0q_s et par
  b0s_s. Pour chacun, rapport effort / optimum, l'optimum étant celui de la tâche 6 (`gap_to_optimum`) : CasADi, meilleur
  de 5 départs d'IPOPT et des deux signes, même état après les 5 images libres, arrivée à l'image où l'épisode lève. Par
  graine, médiane du rapport de chaque bras sur les départs communs ; d_s = log(médiane a0q / médiane b0s), intervalle
  sur les graines qui ont au moins un départ commun, rendu en rapport. Moins de 3 graines utilisables : **non lisible**.
  Rivale « le planificateur seul » lue par le même calcul sous CEM au même budget (H = 42, λ = 0,1). À côté : part de
  puissance positive et demi-oscillations, contre celles de l'optimum ; b3f à la place de b0s. Un optimum qu'IPOPT ne
  trouve pas est compté et écarté.
- **R6, plan d'analyse (JOURNAL, 17/11, 14 h 10).** Sonde procédure A refaite pour chacun des 15 modèles sur le jeu de
  J1 (250 épisodes d'entraînement tirés graine 0, validation sur les épisodes de validation du découpage) ; règle de
  lisibilité inchangée (angle < 0,1 rad, ω < 0,5 rad/s) ; un modèle illisible est rapporté et sorti de R6.
  (a) **Fidélité le long du plan optimal**, H = 42, pour chaque modèle et chacun des 20 départs : plan optimal de la
  vraie physique depuis l'état après les 5 images libres (le meilleur des deux signes, joué avec son signe), cosinus par
  âge d'action, médiane par départ ; lue à côté des tenus sous GD à H = 42, λ = 0,1, modèle par modèle. Attendu écrit
  d'avance, qui ne décide rien : LeHami reste bas (cos −0,95 en J0), LeWM près de 1.
  (b) **Gramien à H = 81** : rapport de trace modèle / oracle, plan nul et plan au hasard (graine 0) de la tâche 7,
  médiane sur les 20 départs (J0 : 0,47 pour LeHami, 1,4 pour LeWM).
  (c) **Montée finale** : angle lu par la sonde à chaque image le long du même plan optimal, contre le vrai ; écart
  maximal ramené dans (−π, π] et première image où il dépasse π/2. Elle est dite retrouvée pour un modèle si, en médiane
  sur les départs, l'écart maximal dépasse π/2 et sa première image est 34 ou plus (les 8 dernières images sur 42).
- **R7, ce que l'analyse ne change pas.** Aucun réglage gelé ne bouge. Les niveaux de budget (affirmation 4) sont
  rapportés en succès selon les secondes de GPU, sans lecture : l'affirmation 4 est celle de J2.

## 2026-11-19 — analyse de J1 : résultats (règles du 18/11, commit 592d6bd)

Rapport : `reports/j1_analyse.md` (13 constats, 4 ouverts) ; tableaux `reports/j1_analyse/tables.md` ; chiffres
`runs/j1_analyse/summary.json`. Calculs sur le Mac (oracle 40 conditions, 15 sondes ≈ 25 min chacune en 3 processus,
optima CasADi en cache), aucune dépense. Lectures testées dans les deux sens (`tests/test_j1.py`).
- **R1, porte : franchie**, par les LeWM seulement : b3f × gradient (16,0 à H = 81, λ = 0 ; 5/5 graines), b3f × GRASP
  (7,8), b0s × gradient (6,8, λ = 0,1), b0s × CEM de LeHami (6,2). LeHami : 0 tenu au budget de base (2 sur 4 000 en
  tout, budget ¼). Le passage à J2 revient à Captain.
- **R2, planchers** : couple nul 0 ; hasard 0,1 tenu et 0,6 levé sur 20. **R3, oracle** : 20/20 à H 42 et 81, 0 à 9.
- **R4, affirmation 1** : lisible selon la règle, D(81, λ = 0,1, b0s) = −3,6 [−5,0 ; −2,2] ; aucun mot écrit d'avance
  ne s'applique ; dégénéré (LeHami à 0 sous les deux planificateurs, D = avantage du gradient pour b0s).
- **R5, affirmation 2** : non lisible (2 graines avec départ commun). À côté : LeHami 21,5 × l'optimum (8 levés),
  b0s 2,2, b3f 1,9.
- **R6** : 15 sondes lisibles. (a) fidélité médiane LeHami −0,10 à +0,03, LeWM 0,98 à 1,00 (attendu retrouvé) ;
  (b) gramien H = 81 / oracle : LeHami 1,6 × 10³ à 3,3 × 10⁶, b0s 1,3 à 4,5, b3f 1,0 à 1,4 ; (c) montée finale non
  retrouvée selon la règle : LeHami décroche plus tôt (π/2 passé en médiane aux images 19,5 à 33, écart 0,46 rad dès
  l'image 12).
- **Ouverts** : décision de J2 (Captain, recommandation : pas de J2 avant diagnostic) ; diagnostic gratuit de la
  divergence de LeHami ; déroulé supervisé 8 → 16/32 « à évaluer » (condition du 17/11 remplie, dépense) ;
  affirmation 2.

## 2026-11-19 — regard indépendant sur J1 (demande de Captain, 11 h 14) : mesures exploratoires, PAS écrites d'avance

Fil « regard indépendant ». Ces mesures ont été définies pendant le regard, après lecture des chiffres de J1 : elles sont
exploratoires et le disent. Rien n'est changé au protocole ; rien n'est commité ; aucune dépense (Mac seulement).
Document : `reports/regard_j1/regard_j1.html` (article, schéma du système) ; chiffres : `reports/regard_j1/resume.json`.
- **Code** : `src/least_action_wm/metrics/stability.py` (exposants de Lyapunov par QR, rythme des réponses, fidélité par
  écart fini, modes d'un pas de saute-mouton, distance aux données, projection) ; `tests/test_stability.py` (9 tests,
  chaque lecture dans les deux sens, avec son mutant) ; `scripts/regard_stabilite.py` (mesure principale, `onestep`,
  `sweep`, `manifold`) → `runs/regard_j1/` ; `reports/regard_j1_resume.py`, `reports/regard_j1_page.py`,
  `reports/regard_j1_texte.html`.
- **Recompte** : tenus et levés des 600 conditions identiques au rapport (a0q 2 et 150, b0s 309, b3f 600 sur 4 000).
- **Constats (12 trouvés, 4 ouverts)** : a0q de J1 conserve le volume (somme des exposants ≈ 1e-8) et étire de 0,06 à
  0,14 par image dans 7 à 14 directions, aux 5 graines ; a0q de J0, même architecture : 0,007 à 0,009, aucune direction.
  Réponse au plus vieux couple à 81 images : 66 à 1 376 fois la vraie (jumeau 0,2 à 1,0). Erreur à un pas égale pour a0q
  et b0s (0,09 à 0,13) ; celle d'a0q quitte les données, celle de b0s reste près d'elles. K a 8 à 13 courbures négatives
  sur 32, V 0 ou 1 : 7 à 13 modes qui étirent. En J1, « q + p » fait 2,5 à 2,7 fois pire que « rien ne bouge » à plus de
  5 rad/s (0,08 en J0) : l'impulsion par différence de 4 images n'est plus une vitesse ; rang du latent sur un tour 3,5 à
  4,1 (1,1 en J0).
- **Ouverts** : cause du repli du latent en J1 (un seul pendule, tige plus longue, couples ±12 : non séparés) ; un LeHami
  stable planifie-t-il ; essai de projection non concluant ; côté LeWM peu couvert (4 graines × 2 départs, b3f non mesuré,
  mesure de direction sans sonde bruitée pour le jumeau).
- **À Captain** (rien d'adopté) : J2 pas tel quel ; porte gratuite avant toute évaluation payante d'un modèle ; petit lot
  écrit d'avance (jeu varié, K définie positive `even_kinetic: quadratic`, seuls et ensemble, 3 graines, ≈ 2 $) ou clore
  le prédicteur à structure. Déroulé supervisé 8 → 16/32 : jugé « déplace le problème » (erreur déjà de 0,39 à 0,66 à la
  8ᵉ image en validation), acceptable seulement en essai symétrique.

## 2026-11-23 — décisions de Captain après le regard indépendant (17 h 10 : « ok vas y applique les changements recommendes »)

Les trois recommandations de `reports/regard_j1/regard_j1.html` (section 8) sont acceptées. Elles modifient le
protocole du 15/11 : les résultats de J1 restent rapportés tels quels, rien n'est effacé.

1. **J2 n'est pas lancé tel quel.** Il mesure LeHami moins LeWM selon le frottement, et LeHami est à 0 partout en J1.
   Avant tout J2 : récrire le témoin « frottement appris, qui doit rester à zéro sans frottement » (un modèle qui ne peut
   rien amortir a intérêt à apprendre un frottement pour se stabiliser). Report signalé, pas un abandon de J2.
2. **La porte gratuite est adoptée**, pour tout modèle, avant toute évaluation payante en boucle fermée. Trois contrôles
   sur le Mac, sans sonde (`metrics.stability.gate`, `scripts/regard_stabilite.py porte`, tests dans les deux sens) :
   - *un pas* : sur 30 épisodes tenus à l'écart, entre 5 et 8 rad/s, erreur à un pas (moitié « position » du coût)
     < 0,30 × celle de « rien ne bouge » ;
   - *étirement* : plus grand exposant à temps fini (médiane des départs) ≤ celui du vrai pendule + 0,05 par image, sur
     le plan nul (81 images) ET sur le plan optimal (42 images) ;
   - *réponse* : réponse au plus vieux couple du plan nul (81 images), modèle ÷ vraie, entre 0,1 et 10.
   Un modèle passe s'il passe les trois ; une mesure manquante vaut un échec. La porte est nécessaire, pas suffisante
   (b0s passe et tient 6,8 épisodes sur 20). Elle décide seulement de payer ou non l'évaluation : un modèle arrêté reste
   rapporté, avec ses trois nombres. Les seuils ont été posés APRÈS avoir vu J1 : ils valent pour la suite, pas comme
   preuve sur J1. Vérifié sur les mesures du 19/11 (`runs/regard_j1/porte.json`) : les 5 a0q de J1 sont arrêtés aux trois
   contrôles ; les 4 b0s de J1 mesurés, a0q et b0s de J0 passent.
3. **Le petit lot « J1-bis » est accepté** (≈ 2 $ d'entraînements). Règles écrites ici AVANT tout entraînement.

### Lot J1-bis : règles écrites AVANT tout entraînement

**Question.** Le prédicteur à forme mécanique peut-il être rendu stable et fidèle sur le pendule faible ? Aucune des
quatre affirmations n'est lue sur ce lot.
**Bras** (tous des variantes de a0q, 35 époques, mêmes réglages que J1, graines 0, 1 et 2 : 9 entraînements) :
- **V** (jeu varié) : a0q inchangé, entraîné sur `weak_pendulum_varie` : les 9 cases de LeHami (longueurs 0,7 ; 1 ; 1,4 m
  × masses 0,5 ; 1 ; 2 kg), 100 épisodes par case (900 en tout, comme J1), couples uniformes dans ±1,22 × m g L
  tenus 3 images (soit ±12 N·m pour le pendule de 1 kg et 1 m, comme en J1 : le même rapport au poids pour chaque
  pendule), même rejet de vitesse, graine 0. Tout le reste comme le jeu de J1. Coût connu : 100 épisodes seulement
  montrent le pendule évalué (1 kg, 1 m) ; il est alors dessiné à l'échelle 1/1,4, comme en J0.
  *Corrigé le 23/11 avant tout entraînement* : la première écriture disait « ±12 N·m pour toutes les cases ». Essai de
  génération (20 épisodes par case, aucun modèle) : avec ±12 N·m, le pendule de 0,5 kg et 0,7 m dépasse le plafond de
  vitesse à chaque tirage (4 000 rejets, 20 épisodes gardés hors plafond) ; avec ±1,22 × m g L, 208 rejets et aucun
  hors plafond. `make_dataset.generate` ne prend qu'un couple maximal commun : option à ajouter, avec son test.
- **K** (énergie cinétique de mécanique) : a0q avec `model.ham_flow.even_kinetic=quadratic` (K = ½ ‖L p‖²), entraîné
  sur le jeu de J1 inchangé.
- **VK** : les deux.
Références déjà mesurées : a0q de J1 (5 graines), b0s de J1, a0q de J0.
**Prédictions, chacune réfutable** (mesures gratuites du 19/11, mêmes scripts) :
- V1 : rang du latent sur un tour (`sweep`) ≤ 2 pour V et VK (J0 : 1,1 ; J1 : 3,5 à 4,1). S'il reste ≥ 3, le repli ne
  vient pas de « un seul pendule dessiné en grand ».
- V2 : « q + p » ÷ « rien ne bouge » entre 5 et 8 rad/s < 1 pour V et VK (J0 : 0,08 ; J1 : 2,5 à 2,7).
- V3 : plus grand exposant sur le plan nul ≤ 0,05 pour V (J0 : 0,008 ; J1 : 0,07 à 0,125).
- K1 : pour K et VK, plus grand exposant sur le plan nul ≤ 0,05. S'il reste au-dessus, l'étirement ne vient pas de la
  courbure négative de K. (Contrôle de construction, pas une prédiction : modes qui étirent ≤ courbures négatives de V.)
- K2, risque écrit d'avance : sans V, l'erreur à un pas de K entre 5 et 8 rad/s peut dépasser celle d'a0q de J1
  (0,60 à 0,68 × « rien ne bouge ») ; rapportée, sans seuil.
**Lecture.** Les trois nombres de la porte et les mesures ci-dessus pour les 9 modèles, graine par graine. Un bras
« passe la porte » si au moins 2 de ses 3 graines la passent. Tout est rapporté, y compris les bras arrêtés.
**Ce qui n'est PAS dans ce lot, et demande une nouvelle décision de Captain** : l'évaluation payante en boucle fermée
d'un bras qui passe. Elle exige d'abord son jumeau : b0s entraîné sur le même jeu (3 graines) pour V et VK.
**Coupures et budget.** Règles R1 à R3 du 18/11 inchangées (la médiane de référence de R2 se prend dans le même bras).
Budget des 9 entraînements : estimation 1,8 $ (≈ 0,2 $ l'un d'après J1), **plafond 3 $**, STOP_ALL au plafond. Une graine
coupée n'est pas remplacée sans Captain.
**À évaluer, pas adopté** (signalé, règle 26) : un quatrième bras « tige courte » (un seul pendule, dessiné à l'échelle
1/1,4) séparerait « jeu varié » de « tige plus courte », que V change ensemble ; + 3 entraînements, ≈ 0,6 $.


### Lot J1-bis : préparation gratuite (23/11, soir, sur le Mac, aucune dépense)

- **Générateur** : `make_dataset.generate(u_max_rel=…)`, couple maximal de la case = u_max_rel × m g L ; défaut inchangé
  (test lent « octet pour octet avec LeHami » toujours vert). Test dans les deux sens : un couple commun de 12 N·m (trop
  large pour 0,5 kg × 0,7 m) et de 4 N·m (trop étroit pour 2 kg × 1,4 m) sont refusés ; un mutant qui oublie L aussi.
  u_max_rel = 12 / g = 1,2232 (le « 1,22 » ci-dessus, exactement ±12 N·m pour 1 kg et 1 m).
- **Jeu** `data/weak_pendulum_varie.h5` (graine 0, 900 épisodes, sha256 29de5b50c93f4247…) : 4 719 tirages rejetés pour
  le plafond de vitesse, 0 épisode gardé au-dessus. **Découpage** : même commande `data_prep.py` que J1 →
  `configs/split_weak_pendulum_varie_episode_srnn_K80_val.15_seed42.json` (630/135/135). L'outil équilibre par
  longueur, pas par masse : le pendule évalué (1 kg, 1 m) a 76 épisodes d'entraînement, 13 de validation, 11 de test.
- **Entraînement** : étape `J1b` (jeu varié) et bras `a0qK` (= a0q + `+model.ham_flow.even_kinetic=quadratic`) dans
  `run/train.py` ; `train.J1BIS` liste les 9 runs (V = J1b/a0q, K = J1/a0qK, VK = J1b/a0qK, graines 0-2). Fumée CPU
  (3 lots) : l'option se charge (K_net absent, L_kin présent), le modèle se relit. `vast_fleet.py go --stage` (une
  flotte par étape : J1b = V + VK sur 2 cartes, J1 = K sur 1 carte) ; le jeu varié part dans le paquet.
- **Mesures** : `regard_stabilite.py`, jalon `JB` (`only JB:V:0`, `onestep JB`, `sweep JB`, `porte`). σ et banque prises
  dans le jeu d'entraînement du modèle (K : celui de J1 ; V et VK : le jeu varié, chaque instant à sa longueur et sa
  masse — réglé par précédent : J0). Toutes les mesures sur le pendule évalué (1 kg, 1 m), comme J1. Fumée réussie.
- **Signalé** : avec 3 graines par bras, R2 (« > 3 × la médiane des pairs ») ne peut jamais se déclencher (il faut au
  moins 3 pairs). Règle laissée telle quelle ; R1, R3 et le plafond restent actifs.
- Tests : 219 verts (hors lents).

### Lot J1-bis : résultats (23/11, nuit)

**Dépense** : 1,42 $ sur 3 $ (V+VK : 2 cartes 5070 Ti à 0,26 $/h, 0,94 $ ; K : 1 carte, 0,49 $). 9 runs à 35/35, aucune
coupure ; une alerte R3 (V graine 1 : meilleure perte à l'époque 7). Le lanceur refuse deux flottes à la fois : K est
parti après V+VK. Machines rendues (`check` vide), modèles dans `runs/vast/j1bis/{J1b,J1}/`.
**Porte** (`runs/regard_j1/porte.json`) : les 9 modèles passent les trois contrôles. Les 3 bras passent la porte.

| bras | un pas ÷ « rien » (5-8 rad/s) | étirement nul / optimal | réponse | rang (`sweep_JB.json`) | « q + p » ÷ « rien » |
| --- | --- | --- | --- | --- | --- |
| V | 0,02 – 0,05 | 0,002–0,006 / 0,004–0,010 | 0,53 – 0,68 | 1,15 – 1,28 | 0,06 – 0,15 |
| K | 0,16 | 0,010–0,012 / 0,017–0,024 | 1,95 – 2,36 | 1,90 – 1,99 | 0,45 – 0,47 |
| VK | 0,15 – 0,18 | 0,009–0,011 / 0,016–0,022 | 1,33 – 1,55 | 2,04 – 2,05 | 0,33 – 0,34 |
| a0q J1 (réf.) | 0,60 – 0,68 | 0,07–0,125 / 0,12–0,14 | 66 – 1 376 | 3,5 – 4,1 | 2,5 – 2,7 |

**Prédictions** :
- V1 (rang ≤ 2 pour V et VK) : **tenue pour V** (1,15 à 1,28), **réfutée de peu pour VK** (2,04 à 2,05 > 2). Le repli
  de J1 (3,5 à 4,1) disparaît dans les deux. K seul, sur le jeu de J1, descend aussi à 1,9-2,0 : le repli ne vient pas
  seulement de « un seul pendule dessiné en grand ».
- V2 (« q + p » ÷ « rien » < 1 pour V et VK) : tenue (0,06 à 0,34).
- V3 (étirement nul ≤ 0,05 pour V) : tenue (0,002 à 0,006).
- K1 (étirement nul ≤ 0,05 pour K et VK) : tenue (0,009 à 0,012). Contrôle de construction : modes qui étirent ≤
  courbures négatives de V, vrai (K : 0 ≤ 0 ; VK : 1 ≤ 1).
- K2 (risque) : ne s'est pas produit, l'erreur à un pas de K (0,16) est 4 fois plus petite que celle d'a0q de J1.
**À noter** : V garde une K à courbure négative (13 à 29 directions sur 32) et des modes en selle (6 à 19), mais leur
croissance par pas est faible (1,01 à 1,02 contre 1,26 pour a0q de J1) : V est stable sans être « mécanique ».
**Rappel** : la porte est nécessaire, pas suffisante ; ses seuils ont été posés après J1. L'évaluation payante en
boucle fermée d'un bras qui passe est une nouvelle décision de Captain (jumeau b0s sur le même jeu d'abord, pour V et VK).

## 2026-11-24 — évaluation en boucle fermée des bras J1-bis : règles écrites AVANT tout entraînement ou chiffre

Accord de Captain (24/11, 12 h 52 : « oui vas y continue on va au bout des choses ») pour la page, le commit et la
préparation ; le montant de l'étape payante attend son « oui » explicite. Rien n'est mesuré à l'heure où ceci est écrit.
**Question.** Un LeHami qui passe la porte gratuite tient-il le pendule faible, et fait-il mieux que son jumeau LeWM
entraîné sur les mêmes images ?
**Modèles.** V, K, VK (3 graines chacun, déjà entraînés) et **B** = b0s (LeWM, configuration de LeHami telle quelle)
entraîné sur le jeu varié, graines 0-2, 35 époques, même lanceur (`--stage J1b`). Jumeaux : V ↔ B, VK ↔ B (même jeu),
K ↔ b0s de J1 graines 0-2 (même jeu, déjà évalués en J1 : leurs conditions sont reprises telles quelles, le code de
l'évaluation n'a changé que pour les jeux à plusieurs pendules — identique quand L = m = 1, vérifié par le test).
**Porte d'abord.** B passe la porte gratuite sur le Mac avant toute évaluation payante. Si B est arrêté, rien n'est
évalué et la question revient à Captain (sans jumeau, V et VK ne se lisent pas).
**Évaluation.** `eval_j1` inchangé (40 conditions par modèle, 20 départs, pendule de 1 kg et 1 m, boucle fermée depuis
les images), σ pris dans le jeu d'entraînement du modèle, chaque épisode à sa longueur et sa masse ; rendu à L_max = 1,4
pour V, VK et B, 1,0 pour K. Cartes 5090 comme J1. Graine du modèle = graine de la paire. Les 4 bras du lot sont
évalués, y compris VK (porte passée ; coût ≈ 0,15 $ par LeHami).
**Lecture** (mêmes règles que J1, R0 à R5 du 18/11, avec 3 graines : intervalle de Student à 95 %, t = 4,303 à 2 degrés) :
- **E1, « planifie ».** Comme R1 : moyenne sur les 3 graines des épisodes tenus sur 20, grille principale (GD, CEM au même
  budget, CEM de LeHami, GRASP ; H 9/21/42/81 ; λ 0/0,1). Un bras « planifie » si au moins une condition atteint 5. On
  rapporte aussi le nombre de graines à 5 ou plus, et que le maximum sur 8 conditions est un choix optimiste.
- **E2, contre le jumeau.** H = 81, GD, budget de base, λ = 0,1 : d_s = tenu(bras_s) − tenu(jumeau_s), moyenne et
  intervalle. Aux 4 horizons et sous les 4 planificateurs à côté. « Mieux que le jumeau » si l'intervalle à 81 est tout
  entier au-dessus de 0 ; « moins bien » s'il est tout entier en dessous ; sinon « pas d'écart lisible ».
- **E3, affirmation 1** (mémoire) : formule de R4 avec le jumeau à la place de b0s. Non lisible si les 12 cases
  (2 modèles × 2 planificateurs × 3 graines) à H = 81, λ = 0,1 ne tiennent aucun épisode.
- **E4, affirmation 2** (moindre action) : formule de R5 (H = 42, GD, départs levés par le bras et son jumeau, effort ÷
  optimum). Il faut les 3 graines utilisables, sinon non lisible.
**Prédictions, chacune réfutable :**
- P1 : V « planifie » (E1). Raison : à la porte, V ressemble à a0q de J0 (un pas 0,02-0,05, étirement < 0,01). Réfutée
  si aucune condition n'atteint 5.
- P2 : K et VK sont en dessous de V sous GD à H = 81 (moyenne sur les graines), leur erreur à un pas étant 3 à 8 fois
  plus grande. Rapportée sans seuil.
- Pas de prédiction de signe pour E2, E3, E4 : c'est la question.
**Budget.** Jumeaux ≈ 0,6 $ (1 carte 5070 Ti, R1-R3), évaluation ≈ 3 $ (cartes 5090) ; total ≈ 3,6 $, plafond proposé
5 $, STOP_ALL au plafond. Le lanceur refuse deux flottes à la fois : jumeaux, puis évaluation du jeu varié (V, VK, B ;
L_max 1,4), puis celle de K (L_max 1,0).

## 2026-11-24 (soir) — évaluation en boucle fermée des bras J1-bis : résultats (règles E1-E4, P1-P2 écrites avant)

Accord de Captain dans le fil (24/11, après-midi : « oui vas y tu peux lancer les tests sur vast.ai », plafond 5 $).
Dépense : jumeaux 0,48 $, évaluation 2,86 $ (4 flottes de cartes 5090), total **3,34 $**. Une carte a été rendue sans
travail (hôte qui refusait la clé SSH). Machines rendues après chaque flotte (`vast_run.py check` : `[]`).
Tableaux : `reports/j1bis_analyse/tables.md` (script `scripts/j1bis_analyse.py`, appariement bras ↔ jumeau testé dans
les deux sens). Données : `runs/j1bis_eval/{J1b,J1}/eval_j1`, jumeau de K = b0s de J1 graines 0-2 (`runs/j1_eval`).

**Totaux sur les 3 graines (40 conditions × 20 départs × 3 = 2 400 épisodes par bras), montés / gardés :**
V 9 / 0 ; VK 45 / 5 ; B 679 / 141 ; K 318 / 20 ; b0s de J1 (graines 0-2) 323 / 144.
Plancher R2 (couples au hasard, J1) : 0,6 monté et 0,1 gardé sur 20 ; V monte moins souvent qu'un couple au hasard
(0,075 sur 20).

**Lecture :**
- **E1.** Aucun bras de J1-bis ne « planifie » : meilleure condition V 0,00, VK 0,33, K 0,67, et le jumeau B 3,00
  (GD, H = 42). Seul b0s de J1 atteint 5 (5,33, GD, H = 81, λ = 0,1). **P1 réfutée** (V : aucun épisode gardé sur 2 400).
- **E2.** V contre B et VK contre B : **pas d'écart lisible** à H = 81 (−0,7 [−2,1 ; +0,8] tous deux), parce que B
  lui-même est presque au plancher à H = 81 (0,67). Le jeu varié rend la comparaison aveugle : elle ne départage rien.
  K contre b0s de J1 : **moins bien que le jumeau**, −4,7 [−7,5 ; −1,8].
- **E3.** K : D = −3,7 [−5,1 ; −2,2] (aucun des mots écrits d'avance, qui ne visaient qu'un signe positif). V et VK :
  −0,7 [−2,1 ; +0,8].
- **E4.** Non lisible pour les trois bras (0 ou 1 graine où le bras et le jumeau lèvent les mêmes départs).
- **P2** (K et VK sous V à GD, H = 81) : **réfutée**, V est à 0 et K à 0,67.

**Ce que ça établit.** Passer la porte gratuite ne suffit pas pour planifier : les 12 modèles la passaient, et aucun
LeHami ne garde le pendule. V, le meilleur à un pas (0,018), est le pire en boucle fermée. L'énergie cinétique
quadratique (K, VK) monte un peu plus souvent que V, mais reste loin de LeWM entraîné sur les mêmes images.
**Ce que ça n'établit pas.** Pourquoi. Le diagnostic est confié à un fil à part (passation
`.agents/notes/passation/sld-diagnostic-echec.md`, demande de Captain du 24/11, 18 h 24).

## 2026-11-24 (nuit) — diagnostic de l'échec de LeHami en boucle fermée (sur le Mac, sans dépense)

Demande de Captain du 24/11 (18 h 24), passation `.agents/notes/passation/sld-diagnostic-echec.md`. Règles et
prédictions écrites avant les chiffres : `reports/diagnostic_echec/regles.md` (deux ajouts horodatés). Scripts :
`scripts/diagnostic_echec.py` (tests 1-4, R, mutants), `scripts/diagnostic_miroir.py`. Données :
`runs/diagnostic_echec/`. Article : `reports/diagnostic_echec/diagnostic.html` (construit par
`reports/diagnostic_echec_page.py`).

**Mesure nouvelle, R** = médiane sur 20 départs de Ĵ_pred(vrai plan optimal, H = 42) ÷ Ĵ_pred(plan nul). Vraie
physique 0,009 ; mutant sans action 1,00 (contrôle dans les deux sens).
- Graine 0, connus avant : b3f 0,16 (123 gardés), b0s J1 0,40 (59), B 0,43 (14), VK 1,06 (1), a0q J1 1,09 (0), V 2,84 (0).
- 9 modèles non lus, R calculé avant les comptes : B1 0,34 (71), B2 0,35 (56), K0 0,52 (6), VK2 0,54 (4), K2 0,59 (4),
  K1 0,59 (10), VK1 1,09 (0), V1 1,46 (0), V2 3,32 (0). **P-R1 tenue** (ρ = −0,87 ≤ −0,5) ; **P-R2 tenue** (R ≥ 1 : 3/3
  au plus 2 gardés ; R ≤ 0,5 : 2/2 au moins 5).

**Autres constats.** V (3 graines) confond haut et bas : j_down/τ ≤ 0,01, distance q haut/bas 0,004 ; VK ne le fait
pas (6-10 τ), donc ce n'est pas propre à LeHami. Aucun modèle ne prédit que le plan optimal atteint le but (b3f 1/20,
autres 0/20). Test 2 (ρ de rang) non lisible : le contrôle positif b3f échoue. Test 4 fragile sauf pour V.

**Ce que ça établit.** L'échec vient de l'ordre que le coût latent donne aux plans, pas du flot ni du gradient. R est
une porte gratuite qui prédit la planification, contrairement à la porte de prédiction du 23/11.
**Reste ouvert.** Choix de Captain : A (écrire le résultat négatif avec R, recommandé), B (R ≤ 0,5 avant toute
dépense), C (changer ce que voit le coût).

## 2026-11-25 — la cause de l'échec de LeHami, bras par bras (sur le Mac, sans dépense)

Demande de Captain (25/11, 10 h 04), plan en 4 étapes validé, passation `.agents/notes/passation/sld-faire-reussir.md`.
Règles écrites avant chaque chiffre, résultats et lectures : `reports/diagnostic_cause/regles.md`. Script :
`scripts/diagnostic_cause.py` (step1-4). Données : `runs/diagnostic_cause/`. Graine 0 sauf V (3 graines à l'étape 3).

- **Étape 1, R_vrai** (le score sur les vraies images de fin, sans prédicteur). Contrôles tenus (b3f 0,08, b0s J1 0,02 ;
  mutant `goal_down` 39,5 ; `goal_moved` 9,5 × B). V 7,3 (aveugle) ; VK 0,10, K 0,008, a0q J1 0,007 (voit) : la perte
  est dans le prédicteur (R ÷ R_vrai de 10 à 156 ; LeWM 2 à 22).
- **Étape 2, déroulé contre vérité.** Contrôles tenus (b3f, `no_action`, `frozen`). a0q J1 : erreur d'un pas 0,16,
  décroche à l'image 7 (jumeau 42,5) → architecture. K : erreur d'un pas 0,010 (comme b3f), dérive sur 42 pas comme son
  jumeau. VK : dérive sous les deux plans.
- **Étape 4, données.** Contrôle `frozen` tenu. Zone sommet 5 % des images, erreur d'un pas de K au sommet 0,010 :
  pas la cause.
- **Étape 3, score.** Contrôle positif `goal_down` réparé par le but moyen ; « p seul » échoue sur B, non lu. V : aucun
  score ne descend sous R_vrai 0,84 (3 graines) → encodeur. Score « σ du but » (σ mesuré sur 200 clips près du but) :
  R VK 1,06 → 0,19, K 0,52 → 0,30, B 0,43 → 0,18, b3f 0,16 → 0,09 ; a0q J1 inchangé (1,17).
- **Erreur évitée** : `torch.median` sur 20 valeurs rend la plus basse des deux du milieu ; remplacé par `np.median`
  (les R de l'étape 3 retombent alors exactement sur ceux du test 2 et de l'étape 1).

**Ce que ça établit.** Une cause par bras : V l'encodeur, a0q l'architecture sans K, K et VK la pondération du score
près du but. Les données ne sont pas en cause. **Reste ouvert** : la boucle fermée de K et VK avec le score « σ du but »
(gratuite sur le Mac), et la décision de Captain sur ce score, qui voit 200 clips proches du but au lieu d'un.

### Suite du 25/11 : score « σ du but » en boucle fermée, et correction du papier 2611.24778
Règles et chiffres : `reports/diagnostic_cause/regles.md`, étapes 5 et 6. Scripts : `scripts/eval_sigma_but.py`,
`scripts/diagnostic_cause.py` (step6). Le Mac a été coupé pendant l'étape 5 ; toutes les conditions étaient déjà au disque.
- **Étape 5 (boucle fermée, gradient, budget 1, λ 0,1, graine 0).** Avec « σ du but » : K 0/20 et 0/20, VK 0 et 0
  (H 42, H 81) ; témoin a0q J1 0 et 0 ; jumeaux B 0 et 1, b0s J1 7 et 5 (avant : 1 et 0 ; 3 et 6). Le score ne répare
  pas LeHami ; R ≤ 0,5 est nécessaire, pas suffisant.
- **Papier « Counterfactual World Models »** (Balestriero, LeCun, Varaku, 18/11), texte principal lu en entier (pas
  les annexes). Déjà au journal : R mesure le contraste d'action, la porte ne dit pas la planification, le repliement
  de l'encodeur de V. Nouveau : la correction par l'écart observé (commande « sans décalage »), demandée par Captain
  (12 h 54). **Étape 6a** : l'écart à 6 images persiste-t-il d'une décision à la suivante ? Contrôles `bruit` 2,01 et
  `biais_sortie` 0,26 tenus (le premier `biais`, injecté dans la dynamique, a raté : 1,66, noté). Tous les modèles :
  ρ_rés 1,39 à 2,15, non persistant → réutiliser l'écart aggraverait l'erreur ; 6b non lancé, comme le papier le
  prévoit sans perturbation qui dure.
- Correction : la boucle libre de l'étape 2 était décalée de `lag` pas pour b3f seul ; corrigée, b3f 0,045 au lieu de
  0,09, lecture inchangée.

**Reste ouvert** : pourquoi K et VK ne planifient pas alors que le score voit et que R passe sous 0,5. Piste : la pente
du gradient (fidélité des sensibilités), mesurable gratuitement.

## 2026-11-25 (soir) — pourquoi le gradient ne trouve pas le plan : préférence et pente (sur le Mac, sans dépense)

Passation `.agents/notes/passation/sld-pente-gradient.md`. Règles écrites avant les chiffres, ajout horodaté et
résultats : `reports/diagnostic_cause/regles.md`, étape 7. Script : `scripts/diagnostic_pente.py` ; `central_diff`
ajouté à `metrics/sensitivity.py`, testé dans les deux sens (`tests/test_sensitivity.py` : vrai 3·10⁻¹⁰, mutant
« demi-pas » 4,3).
- **Abandon noté avant lecture** : la pente du score sur les vraies images vaut 0 par marches (rendu PIL sans
  anticrénelage, moins d'un pixel pour une petite poussée). Remplacée par l'instrument R6(a) de J1 (sensibilités
  ∂(θ_H, ω_H)/∂u le long de u*, sonde refaite) sur K et VK.
- **7b (lu, contrôles tenus : b0s J1 0,989 comme en J1, mutant `signe` 0,02)** : K 0,81 « suit » (11/20 départs ≥ 0,7),
  VK −0,02 « ne suit pas ».
- **7a (non lu : mutant `decale` 0,55 au lieu de < 0,5)** : bruts K 0,05, VK 0, B 0, b0s J1 0,60 ; objectif(u*) ÷
  objectif(plan du gradient) K 45, VK 6,1, B 54, b0s J1 0,67.

**Ce que ça établit.** Pour K, la pente n'est pas la cause principale : ses sensibilités suivent la vraie physique.
VK cumule une pente fausse. **Reste ouvert** : lire 7a avec un contrôle plus fort (à écrire avant) ; si K préfère bien
son plan, la cause est l'image qu'il se fait de la fin du vrai plan (dérive sur 42 pas, étape 2).
- **Suite (26/11, 0 h 48, demande de Captain)** : contrôle plus fort écrit avant son chiffre (`nul`, u* lu comme plan
  nul ; −u* écarté car miroir exact au départ 0) : p_oracle 0,15, tenu. **7a lu** : K et VK « ne veut pas u* » (0,05 et
  0), B de même, b0s J1 mixte (0,60). La recherche n'est pas en cause ; la piste pente s'arrête. Cause restante pour K :
  la fin du vrai plan mal imaginée (dérive sur 42 pas).

## 2026-11-26 — décision de Captain : écrire le résultat négatif, puis un seul essai « déroulés longs »

Accord de Captain dans le fil (26/11, 11 h 31) : « oui on peut dans un premier temps faire 3 puis tu peux faire 2 avec
un plafont de 5$ mais on reste vers les 3$ ».
- **Option 1 écartée** (réentraîner V avec K) : c'est le bras VK de J1-bis, déjà entraîné et évalué (encodeur réparé,
  dérive 0,83 au repos, pente −0,02, préférence 20/20).
- **Option A faite** : `reports/negative_result.md` (en anglais, pour le README et le site), README et page mis à jour
  (étape 7 ajoutée à la partie 9).
- **Lecture proposée, pas mesurée** (règle 26 : à évaluer) : b0s J1 dérive autant que K à 42 pas (n_libre 0,54 contre
  0,50) mais dép_action 2,7 contre 52 (K) et 40 (B) ; le planificateur trouverait les plans où le modèle se trompe en
  sa faveur. Fait vérifié : a0q et b0s s'entraînent sur 8 pas déroulés (clips de 14 et 11 images), planifient sur 42.
- **Option 2 acceptée** : K réentraîné sur des déroulés plus longs, plafond 5 $, viser 3 $. Règles et devis écrits
  avant tout lancement, dans une entrée à part.

## 2026-11-26 — essai « déroulés longs » (bras KL) : règles écrites AVANT tout entraînement ou chiffre

Accord de Captain (26/11, 11 h 31, cité plus haut) : plafond 5 $, viser 3 $.
**Bras KL** : K inchangé (a0q + `+model.ham_flow.even_kinetic=quadratic`, jeu de J1), sauf `num_preds=45` : clips de
46 images = 4 d'ancrage + **40 pas déroulés** + 2 de queue (K : 8 déroulés), proche de l'horizon planifié (42 images).
35 époques, graines 0, 1, 2, tout le reste comme K. Coût connu : 22 050 clips d'entraînement au lieu de 42 210 (les clips
restent dans les 80 premières images de chaque épisode).
**Mesures gratuites, sur le Mac, mêmes scripts et mêmes seuils que les étapes 2, 5 et 7** (graine 0, puis 1 et 2) :
- **L1, dérive** (étape 2) : prédiction n_libre(42 | u*) < 0,5 et dép_action < 3 (K : 0,50 et 52).
- **L2, préférence** (7a, score « σ du but ») : prédiction p ≥ 0,3, KL sort de « ne veut pas u* » (K : 0,05).
- **L3, boucle fermée sur le Mac** (étape 5 : gradient budget 1, H 42 et 81, λ = 0,1, score actuel et « σ du but »,
  20 départs) : prédiction au moins 5 tenus sur 20 dans une des 4 conditions (K : 0 partout ; b0s J1 : 3 à 7).
- Contrôles refaits dans le même passage, comme aux étapes 2, 5, 7 (b3f n_libre < 0,5 ; mutant `no_action` ; a0q J1
  ≤ 1 tenu sur 20 ; p_oracle ≥ 0,9 et mutant `nul` < 0,5). Un contrôle raté : sa mesure n'est pas lue. La porte
  gratuite du 23/11 est mesurée et rapportée.
**Lecture.**
- « Les déroulés longs réparent K » si L3 tient sur au moins 2 graines sur 3. Alors seulement, évaluation payante sur la
  grille de J1-bis (40 conditions, 3 graines, ≈ 1 $), lue comme E1 et E3 contre K et le jumeau b0s de J1.
- « Moins de dérive, pas de planification » si L1 tient et L3 non : la lecture « le planificateur exploite l'erreur »
  reste ouverte, une dérive plus petite ne suffit pas.
- « Ne change rien » si L1 ne tient pas.
**Devis** (Mac, 26/11, 60 pas MPS et 8 pas CPU, journaux `runs/essai_long/`) : un pas à 40 déroulés est 1,8 (CPU) à
6,8 fois (MPS) plus lent qu'à 8, sur deux fois moins de clips : une époque coûte 0,9 à 3,5 fois celle de K. K de
J1-bis ≈ 0,16 $ par entraînement (lot de 9 à 1,42 $), donc 3 graines ≈ 0,5 à 1,7 $ ; évaluation payante éventuelle
≈ 1 $. Mémoire : 6,4 Go résidents sur CPU en fp32 contre 2,1 Go, une carte de 16 Go suffit. Sur MPS, 40 déroulés
plantent (délai de garde de l'écran du Mac), sans effet sur une carte louée. Plafond de la flotte 5 $ ; si la
première époque projette plus de 3 $ d'entraînement, arrêt et retour vers Captain.
- **Ajout avant tout chiffre de KL (26/11, 12 h 30)** : la boucle fermée au score actuel (L3) tourne sur le Mac par
  `scripts/eval_sigma_but.py <modèles> <conditions> actuel` (même code, σ du score inchangé, sorties
  `runs/diagnostic_cause/eval_actuel/`). Contrôle de cette voie : b0s J1 graine 0 doit y redonner son résultat de
  l'évaluation payante de J1 à ± 2 tenus près (H 42 et H 81, gradient budget 1, λ = 0,1). Sinon L3 au score actuel
  n'est pas lu (« σ du but » reste lu).
- **Contrôle de la voie « score actuel » sur le Mac (26/11, 13 h 30, avant tout chiffre de KL)** : b0s J1 graine 0
  tient 3/20 à H 42 (payant : 3) mais **9/20 à H 81 (payant : 6)**, écart 3 > 2 → **raté** ; a0q J1 0 et 0 (≤ 1, tenu).
  Selon la règle, L3 au score actuel n'est pas lu ; L3 se lit au score « σ du but » seul. Raison probable, notée sans
  changer la règle : le gradient sur CPU du Mac et sur la carte ne suit pas exactement le même chemin à H 81.

## 2026-11-26 — essai KL : graine 0 (règles écrites avant, entrée ci-dessus)
Entraînement : 35/35 époques sur une 5070 Ti, 0,32 $, carte rendue (alerte R3 à l'époque 24 : pas de mieux strict
en 10 époques, meilleure val 0,457). Mesures sur le Mac, journaux `runs/essai_long/log_kl_*_s0.txt`.
- **Contrôles** : b3f n_libre(42 | u*) 0,045 < 0,5 ; mutant `no_action` dép_action 93 et n_libre 1,06 ; p_oracle 1,00 ;
  mutant `nul` 0,15 < 0,5 ; a0q J1 au « σ du but » 0 et 0 (étape 5, même code, non refait) → tous tenus.
- **L1, dérive** : n_libre(42 | u*) **1,54** (K 0,50), dép_action **70** (K 52), n_1pas 0,037 (K 0,010), t_div 37
  → **non tenue**.
- **L2, préférence** : p = **0,00** → « ne veut pas u* » (K 0,05) → **non tenue**. Pente 7b : c_s 0,35, mixte (K 0,81).
- **L3, boucle fermée « σ du but »** : **0/20 à H 42 et 0/20 à H 81**, aucun pendule levé → **non tenue**.
- Limite connue, écrite avant (coût des clips longs) : à époques égales, KL fait deux fois moins de pas d'optimisation
  que K ; son erreur d'un pas est 3,7 fois celle de K. Lecture finale après les graines 1 et 2.

## 2026-11-26 — essai KL : graines 1 et 2, lecture finale
Entraînement des graines 1 et 2 : une 5070 Ti, 35/35 époques chacune, 2 h 22, ≈ 0,50 $ ; un premier hôte rendu sans
travail (SSH absent, ≈ 0,03 $). **Dépense totale de l'essai ≈ 0,85 $** (plafond 5 $). Aucune instance restante.

| graine | n_libre(42 \| u*) | dép_action | n_1pas | p (7a) | c_s (7b) | tenus H 42 / H 81 (σ du but) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 1,54 | 70 | 0,037 | 0,00 | 0,35 | 0 / 0 |
| 1 | 1,15 | 19 | 0,030 | 0,00 | −0,07 | 0 / 0 |
| 2 | 1,21 | 21 | 0,038 | 0,00 | 0,07 | 0 / 0 |
| K (rappel) | 0,50 | 52 | 0,010 | 0,05 | 0,81 | 0 / 0 |

Contrôles du passage tenus (p_oracle 1,00 sur les trois graines ; voir graine 0). **Lecture (règle écrite avant) :
« ne change rien »** : L1 ne tient sur aucune graine (la dérive à 42 pas est plus forte que celle de K, pas plus
faible), L2 et L3 non plus. Pas d'évaluation payante (règle). Ce que ça n'établit pas : l'effet des déroulés longs à
nombre de pas d'optimisation égal (KL en fait deux fois moins que K, et son erreur d'un pas est 3 à 4 fois celle de K) ;
la lecture « le planificateur exploite l'erreur » n'est ni confirmée ni écartée.

## 2026-11-26 — étape 8 : ensemble pessimiste (3 graines de K), gratuit, sur le Mac
Règles écrites avant : `reports/diagnostic_cause/regles.md`, étape 8. Code : `src/least_action_wm/planning/ensemble.py`,
`scripts/ensemble_pessimisme.py`, tests `tests/test_ensemble.py` (copies passent, mutant `ecart_lignes` échoue).
- Contrôles tenus : K graine 0 seule redonne 7a (0,05) et le plan de la boucle de l'étape 5 (écart 0) ; p_oracle 1,00.
- 8a : R = 0,054 (≥ 2 attendu) : désaccord 20 fois plus petit sur les plans du gradient que sur u*.
- 8b : p = 0,05 à β = 0, 1, 3 : la pénalité ne ramène pas vers u*.
- Lecture « non concluant » : biais commun aux trois graines (u* prédit 718, plans 32 ; vrai 0,012 contre 0,56).
- 8c et le mutant `nul` non lancés : ils ne changent pas la lecture. Dépense 0 $. Suite : décision de Captain.

## 2026-11-26 — étape 9 : boucle de données (KD), ≈ 0,6 $
Règles écrites avant (regles.md, étape 9). Feu vert : message de Captain du 26/11 (Vast raisonnable), relayé.
Jeu `data/weak_pendulum_boucle.h5` (J1 + 240 épisodes joués par K depuis 60 départs neufs, en entraînement seulement),
code `src/least_action_wm/data/boucle.py`, `scripts/boucle_donnees.py`, tests `tests/test_boucle.py` ; étape `J1D` dans
train.py ; `vast_fleet.py go --ignore-instance` (une autre machine du compte ne bloque plus le lancement, test dans les
deux sens). Une 5070 Ti, 3 graines, 35 époques, ≈ 0,6 $, détruite. Points : `runs/vast/kd/a0qK_s{0,1,2}`.
- D1 biais 51 / 58 / 91 (K ≈ 22) ; D2 p = 0 ; D3 0/20 tenus partout. Contrôle p_oracle ≥ 0,95 tenu.
- Lecture « ne change rien » : l'erreur est sur le vrai plan (u*), que les données jouées ne visitent pas.

## 2026-11-26 — clôture des réparations de LeHami
Captain (26/11, 22 h 51) : « on arrête ici », pas de test « données de montée ». Rapport négatif complété (étapes 8 et
9), page mise à jour. J2 à J5 restent reportés. Dépense du jour : KL ≈ 0,85 $ + KD ≈ 0,6 $.

## 2026-11-30 — corrections des textes publics (audit du 30/11)
- « 12 sur 12 » précisé : 12/12 dans les fenêtres imprimées du papier (la règle écrite avant J0), 11/12 sur les graines
  brutes, 10/12 avec l'écart type de population (déjà au rapport j0_analyse du 17/11, point 5 ; pas remonté dans le README
  ni dans le rapport anglais).
- « Pendule avec frottement » retiré : le code sait simuler un frottement, mais tous les essais ont tourné avec γ = 0.
- « Tenu 1 s » = 10 images à 0,1 s, soit 0,9 s. Avec 11 images, le témoin b3f passe de 15,0 à 13,8 sur 20, LeHami reste à 0.
- Le contrôle « plan nul » de l'étape 7a a été écrit après l'échec du contrôle décalé, chiffres bruts connus : la préférence
  de K et VK est dite indicative dans le rapport anglais.
- Preuves : les fichiers qui portent les verdicts (86 Mo) sont copiés hors du Mac, avec leurs empreintes dans
  `evidence/runs_manifest.sha256` ; un clone neuf les relit et redonne les tables de J1 et J1-bis à l'identique.
