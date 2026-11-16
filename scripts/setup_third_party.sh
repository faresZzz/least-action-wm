#!/usr/bin/env bash
# Clone the pinned upstream repos into third_party/ and apply the Mac (MPS) patch to LeHami.
# Safe to rerun: existing clones are checked out at the pinned commit again.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TP="$ROOT/third_party"
mkdir -p "$TP"

clone_at() {  # url dest full-40-char-sha
  [ -d "$2/.git" ] || git clone --quiet --no-tags "$1" "$2"
  git -C "$2" cat-file -e "$3^{commit}" 2>/dev/null || git -C "$2" fetch --quiet --no-tags origin "$3"
  git -C "$2" checkout --quiet --detach "$3"
  [ "$(git -C "$2" rev-parse HEAD)" = "$3" ] || { echo "pinned commit mismatch in $2" >&2; exit 1; }
}

clone_at https://github.com/rominay/LeHami.git "$TP/LeHami" f76f65f8b99afb6b7e3063f573645d3e2f290ede
clone_at https://github.com/galilai-group/stable-worldmodel.git "$TP/stable-worldmodel" 21446f1ede6d5284e981bd7b47f432b994e6d812
# LeHami imports LeWorldModel from this exact path (it adds it to sys.path itself).
clone_at https://github.com/lucas-maes/le-wm "$TP/LeHami/lehami/models/third_party/leworldmodel" \
  8edfeb336732b5f3ce7b8b210d0ba370a09e2cac
# Official GRASP code (MIT): the source of planning/grasp.py, kept for reference, not imported.
clone_at https://github.com/michael-psenka/le-wm-grasp.git "$TP/le-wm-grasp" 94be3c42aa2f0867c6cb1e38bda498b293b6921e

PATCH="$ROOT/patches/lehami_mps.diff"
if git -C "$TP/LeHami" apply --reverse --check "$PATCH" 2>/dev/null; then
  echo "MPS patch already applied"
else
  git -C "$TP/LeHami" apply "$PATCH"
  echo "MPS patch applied"
fi
