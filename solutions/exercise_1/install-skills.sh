#!/usr/bin/env bash
# Fallback when the skills path of opencode.jsonc does not work:
# copy the skill answering question 4 from google-deepmind/science-skills.
# Usage: ./solutions/exercise_1/install-skills.sh [target-folder]
# Default target: exercise_1/.opencode/skills/, where OpenCode looks for project skills.
set -euo pipefail

PRACTICAL_DIR="$(cd "$(dirname "$0")/../../exercise_1" && pwd)"
TARGET="${1:-$PRACTICAL_DIR/.opencode/skills}"
# gnomad_database: question 4 · uv: needed to run its scripts
SKILLS="gnomad_database uv"

# Download the skills repository in a temporary folder
TMP="$(mktemp -d "${TMPDIR:-/tmp}/science-skills.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
git clone --quiet --depth 1 https://github.com/google-deepmind/science-skills "$TMP/repo"

# Copy each skill in a folder named after the `name` field of its SKILL.md,
# OpenCode ignores a skill when the two do not match (gnomad_database -> gnomad-database)
mkdir -p "$TARGET"
for skill in $SKILLS; do
  name="$(sed -n 's/^name:[[:space:]]*//p' "$TMP/repo/skills/$skill/SKILL.md" | head -1)"
  rm -rf "${TARGET:?}/$name"
  cp -r "$TMP/repo/skills/$skill" "$TARGET/$name"
  echo "Installed $name in $TARGET/$name"
done

# The skill scripts are run with uv
command -v uv >/dev/null || echo "uv not found, it must be preinstalled in the JupyterLab image"
