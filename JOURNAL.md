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
