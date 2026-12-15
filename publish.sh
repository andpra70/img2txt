#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
git add .
git commit -a -m "Update img2txt"
git push
