#!/usr/bin/env bash
# Copy ~/lab2 from the container to this directory. Same-named local files are overwritten.
set -euo pipefail
dest="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ssh edgeai 'tar -C ~/lab2 --exclude=envs --exclude="*.pth" --exclude="*.pt" --exclude="*.safetensors" --exclude="*.bin" --exclude=__pycache__ --exclude=.ipynb_checkpoints -cf - .' \
  | tar -xf - -C "$dest"
echo "Pulled ~/lab2 to $dest"
