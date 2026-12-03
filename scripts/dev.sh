#!/usr/bin/env bash
# Local static server.
#   scripts/dev.sh        repo root on port 8000: Sveta's site and the photo manager
#   scripts/dev.sh olga   builds dist/ (Olga's site) and serves it as the root on
#                         port 8001, laid out like olgazai.com, so her images/
#                         and texts/ load from her folders. Viewing dist/ through
#                         the port-8000 server shows Sveta's root images instead.

set -euo pipefail

cd "$(dirname "$0")/.."   # repo root

case "${1:-}" in
  olga)
    python3 scripts/build_site.py olga --strict
    echo
    echo "Olga's site > http://localhost:8001/"
    echo "Photo manager > http://localhost:8001/admin/?site=olga"
    echo
    exec python3 -m http.server 8001 --directory dist
    ;;
  "")
    echo "Sveta's site > http://localhost:8000/"
    echo "Sveta > http://localhost:8000/admin/?site=sveta"
    echo "Olga  > http://localhost:8000/admin/?site=olga"
    echo
    exec python3 -m http.server 8000
    ;;
  *)
    echo "usage: scripts/dev.sh [olga]" >&2
    exit 2
    ;;
esac
