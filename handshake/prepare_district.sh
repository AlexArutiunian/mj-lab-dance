#!/usr/bin/env bash
# Download only selected MolmoSpaces scenes/categories and 14 small CC0 GLBs.
set -euo pipefail
cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
for index in 0 1 2 3; do
  /home/al/.venvs/molmo-assets/bin/python -m handshake.download_world_assets --index "$index"
done
/home/al/.venvs/fab-l/bin/python -m handshake.district_assets
