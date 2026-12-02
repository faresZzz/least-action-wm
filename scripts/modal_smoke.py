"""Test minimal de Modal : un conteneur à GPU T4 affiche `nvidia-smi` (≈ 15 s, moins d'un centime).

Lancer (après `modal setup`, avec l'accord de Captain) :
    .venv/bin/modal run scripts/modal_smoke.py
Ce n'est PAS le lanceur d'entraînement (tâche 10) : aucune donnée, aucun modèle.
"""
import subprocess

import modal

app = modal.App("lawm-modal-smoke")
image = modal.Image.debian_slim(python_version="3.12")
GPU = "T4"  # le moins cher ; le test garde ce choix économique
CHEAP_GPUS = {"T4", "L4"}


def check_gpu(report: str) -> str:
    """Accepte `nom, mémoire` renvoyé par nvidia-smi ; lève une erreur si aucune carte n'est visible."""
    name = report.strip().splitlines()[0].split(",")[0].strip() if report.strip() else ""
    if not name:
        raise RuntimeError(f"aucun GPU visible dans le conteneur : {report!r}")
    return name


@app.function(image=image, gpu=GPU, timeout=120)
def gpu_info() -> str:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    ).stdout
    return out


@app.local_entrypoint()
def main():
    out = gpu_info.remote()
    print("GPU vu par le conteneur :", check_gpu(out), "|", out.strip())
