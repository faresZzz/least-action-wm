#!/usr/bin/env bash
# Clone the pinned upstream repos into third_party/ and apply the Mac (MPS) patch to LeHami.
# Safe to rerun: existing clones are checked out at the pinned commit again.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TP="$ROOT/third_party"
mkdir -p "$TP"

clone_at() {  # url dest commit
  [ -d "$2/.git" ] || git clone --quiet "$1" "$2"
  git -C "$2" fetch --quiet origin "$3" 2>/dev/null || true
  git -C "$2" checkout --quiet "$3"
}

clone_at https://github.com/rominay/LeHami.git "$TP/LeHami" f76f65f
clone_at https://github.com/galilai-group/stable-worldmodel.git "$TP/stable-worldmodel" 21446f1
# LeHami imports LeWorldModel from this exact path (it adds it to sys.path itself).
clone_at https://github.com/lucas-maes/le-wm "$TP/LeHami/lehami/models/third_party/leworldmodel" \
  8edfeb336732b5f3ce7b8b210d0ba370a09e2cac

PATCH="$ROOT/patches/lehami_mps.diff"
if git -C "$TP/LeHami" apply --reverse --check "$PATCH" 2>/dev/null; then
  echo "MPS patch already applied"
else
  git -C "$TP/LeHami" apply "$PATCH"
  echo "MPS patch applied"
fi
