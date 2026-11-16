# Lancer sur Modal (GPU loué)

État au 16 novembre 2026 : client installé, compte relié (profil `fareszzz`), test CPU et test GPU T4 réussis (Tesla T4, 15 Go). Le lanceur d'entraînement
J0/J1 reste à écrire (tâche 10) ; cette note dit sur quoi il peut s'appuyer.

## Prérequis (déjà faits)
- Client : `uv pip install modal` dans `.venv`, déclaré dans l'extra `gpu` de `pyproject.toml` (`uv pip install -e ".[gpu]"`).
- Connexion : `.venv/bin/modal setup` (navigateur). Le jeton est dans `~/.modal.toml`, **hors du dépôt : ne jamais le lire,
  le copier ni le commiter**. Vérifier sans l'ouvrir : `.venv/bin/modal profile list`.
- Compétence Modal pour les agents : `.venv/bin/modal skills install --claude -y` (met `.claude/skills/modal/`, ignoré par git).
  Sur ce Mac, ajouter `SSL_CERT_FILE=$(.venv/bin/python -c "import certifi;print(certifi.where())")` devant, sinon le
  téléchargement des docs échoue (certificats). `modal run` marche sans.

## Commandes
```bash
.venv/bin/modal run scripts/modal_get_started.py      # CPU : « the square is 1764 »
.venv/bin/modal run scripts/modal_smoke.py            # GPU T4, ~15 s : nom de la carte (accord de Captain avant)
.venv/bin/modal run --detach <script.py>              # entraînement long : survit à la fermeture du terminal
.venv/bin/modal app list                              # voir et arrêter ce qui tourne (modal app stop <id>)
```
Lancer sans terminal attaché (journaux en texte brut). Une facture surprise vient presque toujours d'une application
restée active : toujours vérifier `modal app list` après un lancement.

## Ce qu'il faut savoir pour la tâche 10 (tiré des docs Modal, version 1.6.4)
- **Durée** : une fonction a 5 min par défaut ; réglable de 1 s à 24 h (`@app.function(timeout=...)`). Un entraînement de
  10 à 16 h sur Mac tient dans une seule exécution, mais il faut **écrire des points de reprise** pour pouvoir repartir.
- **Stockage** : un `modal.Volume` (créer avec `modal volume create <nom> --version=2`) garde jeux de données et points de
  reprise entre exécutions ; `volume.commit()` après écriture. Le jeu de données `data/` est hors git : le pousser une fois
  dans un Volume (`modal volume put`), pas à chaque lancement.
- **GPU** : `gpu="T4"|"L4"|"A10"|"L40S"|"A100"|"H100"`. Les prix changent : lire https://modal.com/pricing avant de
  chiffrer. Budget SLD : 20 à 50 $.
- **Image** : `modal.Image.debian_slim(python_version="3.12")` puis `pip_install` ; le dépôt épingle Python 3.12 et des
  dépendances locales (`third_party/`, correctif MPS inutile sous CUDA) : à ajouter via `add_local_dir`.
- **Correctif MPS** : valable uniquement sur Mac. Sous CUDA, `autograd.grad(V.sum(), x)` est correct, mais le lanceur ne
  doit pas appliquer le patch par erreur.
- Aucun entraînement réel sans feu vert de Captain.
