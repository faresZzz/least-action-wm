# Lancer sur Modal (GPU loué)

État au 16 novembre 2026 : client installé, compte relié (profil `fareszzz`), test CPU et test GPU T4 réussis (Tesla T4, 15 Go). Lanceur J0/J1
écrit et testé (tâche 10, `scripts/modal_train.py`) : test de fumée sur processeur réussi le 16/11, puis disque supprimé.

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
  chiffrer. Budget least-action-wm : 20 à 50 $.
- **Image** : `modal.Image.debian_slim(python_version="3.12")` puis `pip_install` ; le dépôt épingle Python 3.12 et des
  dépendances locales (`third_party/`, correctif MPS inutile sous CUDA) : à ajouter via `add_local_dir`.
- **Correctif MPS** : écrit pour le Mac. L'image Modal copie LeHami avec ce correctif : il est sans effet sous CUDA
  (même gradient, `ones_like` au lieu de `.sum()`), comme noté au JOURNAL (tâche 10).
- Aucun entraînement réel sans feu vert de Captain.

## Le lanceur J0/J1 (tâche 10)

`scripts/modal_train.py` appelle `least_action_wm.run.train.train`, le même code que sur le Mac (`tests/test_train.py`).
```bash
.venv/bin/modal run scripts/modal_train.py --stage J0                  # affiche le plan, ne lance RIEN
.venv/bin/modal run --detach scripts/modal_train.py --stage J0 --go    # GPU payant : feu vert de Captain
.venv/bin/modal run --detach scripts/modal_train.py --stage J1 --arms a0q --seeds 0,1 --go
.venv/bin/modal run scripts/modal_train.py --smoke --go                # processeur, 1 époque puis reprise (centimes)
LAWM_GPU=L4 .venv/bin/modal run scripts/modal_train.py --smoke --gpu --go  # pareil sur le vrai chemin GPU (accord de Captain)
.venv/bin/modal run --detach scripts/modal_train.py --evaluate --go  # porte de J0 sur les points du Volume (payant)
LAWM_GPU=L4 .venv/bin/modal run scripts/modal_train.py --smoke --gpu --evaluate --go  # toute la porte en miniature
```
- **Jeux** : `data/pendulum_swingup.h5` (J0 : script de LeHami, arguments de `prepare_actuated_data.sh`) et
  `data/weak_pendulum.h5` (J1 : `data/make_dataset.py`), envoyés une fois sur le Volume `lawm-train` par le lanceur.
- **Reprise** : un conteneur par run, relancé par Modal après une préemption ; il repart du `last.ckpt` le plus récent
  du Volume. Le meilleur point est cherché sur tous les lancements du run (Lightning oublie son meilleur score quand
  le dossier change). Plafond 4 h par run et 1 réessai (à réajuster après la mesure de J0) ; les runs sont lancés
  avec `spawn`, ils continuent si le Mac dort. Un run fini n'est que republié (`best.ckpt`, `last.ckpt`, `config.yaml`, `done.json`).
- **Porte de J0** (`--evaluate`) : les tables 1 et 2 de LeHami sur les `best.ckpt` de J0 du Volume, sur GPU ; le
  travail est copié sous `j0_eval/` du Volume (même en cas d'échec, avec `eval.log`), le rapport écrit dans
  `reports/j0_gate.md`. En fumée : petits points des deux modèles, 2 épisodes, 1 graine, rapport dans `runs/j0_eval_smoke/`.
- **Piège** : un `modal run` sans `--detach` meurt avec le terminal ou la session qui l'a lancé (Modal annule alors
  l'appel en cours). La porte attend son résultat : la lancer avec `nohup caffeinate -i …`.
- **Piège** : même sans `--go`, `modal run` recrée un Volume `lawm-train` vide ; le supprimer après un simple affichage du plan.
- **GPU** : `LAWM_GPU=L40S` par défaut ; le T4 est refusé (LeHami entraîne en bf16).
- **Fumée du 16/11** : image construite (uv sync sur notre `uv.lock`), jeu envoyé, 1 époque puis relance à 2 : la
  relance n'a entraîné que l'époque 2 (« resume OK »), points publiés. Corrigé ensuite : le chemin du meilleur point
  noté par Modal (`/__modal/volumes/<id>/…`) est ramené dans le cache du run.
- **Nettoyer après** : `.venv/bin/modal volume delete lawm-train --yes` (le stockage des Volumes est facturé, compté
  une fois par jour, jusqu'à 4 jours après suppression) et vérifier `.venv/bin/modal app list` (rien en « running »).
  Récupérer d'abord les points : `.venv/bin/modal volume get lawm-train checkpoints/ runs/modal/`.
