"""Prépare une page projet pour la publier en Artifact privé sur claude.ai.

L'Artifact enveloppe lui-même la page dans <!doctype html><html><head><body> : on retire donc
ces balises (et les deux meta que l'enveloppe fournit déjà) d'une copie de la page.
La page locale reste un document HTML complet, à ouvrir tel quel dans un navigateur.

Usage : python3 preparer_artifact.py index.html  ->  _artifact/index.html
"""

import re
import sys
from pathlib import Path

ICI = Path(__file__).resolve().parent
A_RETIRER = re.compile(
    r'^\s*(<!doctype html>|<html[^>]*>|</html>|<head>|</head>|<body[^>]*>|</body>|'
    r'<meta charset="utf-8">|<meta name="viewport"[^>]*>)\s*$',
    re.IGNORECASE,
)


def preparer(nom: str) -> Path:
    source = ICI / nom
    lignes = source.read_text(encoding="utf-8").splitlines()
    gardees = [ligne for ligne in lignes if not A_RETIRER.match(ligne)]
    assert any("<title>" in ligne for ligne in gardees[:10]), "le <title> doit rester en tête de page"
    sortie = ICI / "_artifact" / nom
    sortie.parent.mkdir(exist_ok=True)
    sortie.write_text("\n".join(gardees) + "\n", encoding="utf-8")
    return sortie


if __name__ == "__main__":
    print(preparer(sys.argv[1] if len(sys.argv) > 1 else "index.html"))
