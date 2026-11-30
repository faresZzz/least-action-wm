# Evidence outside git

`runs/` (18 GB) is not in git. The files that carry the verdicts of J0, J1, J1-bis and the diagnosis (about 86 MB,
2 038 files) were copied off this Mac on 30 November 2026. `runs_manifest.sha256` lists each file with its SHA-256,
relative to `runs/`.

Check a copy: `cd <copy>/runs && shasum -a 256 -c path/to/evidence/runs_manifest.sha256`.

Checked on 30 November 2026: a fresh clone of this repository, with `runs/` restored from the copy only, regenerates
`reports/j1_analyse/tables.md` and `reports/j1bis_analyse/tables.md` byte for byte
(`scripts/j1_analyse.py`, `scripts/j1bis_analyse.py`; witness b3f 15.0, twin b0s 6.8, LeHami 0).
