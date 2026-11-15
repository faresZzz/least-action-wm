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
