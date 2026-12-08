#!/bin/bash
# Copy a local file or folder to the MareNostrum 5 project area through a BSC transfer node.
# Compute and login nodes are treated as offline, so models and images go this way.
# Usage: BSC_USER=<user> BSC_DEST=/gpfs/projects/<group>/... scripts/transfer.sh <local-path> [pull]
set -euo pipefail
: "${BSC_USER:?set BSC_USER}" "${BSC_DEST:?set BSC_DEST}"
SRC="${1:?local path}"
HOST="${BSC_TRANSFER_HOST:-transfer1.bsc.es}"

if [[ "${2:-}" == "pull" ]]; then
    rsync -av --partial --info=progress2 "$BSC_USER@$HOST:$BSC_DEST" "$SRC"
else
    rsync -av --partial --info=progress2 "$SRC" "$BSC_USER@$HOST:$BSC_DEST"
fi
