#!/usr/bin/env bash
# Refresh bundled warehouse from Massive (author only).
# Usage: export MASSIVE_API_KEY=your_key && ./refresh_data.sh
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -d .venv ]]; then
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt -r requirements-download.txt
fi
.venv/bin/python download_data.py
echo "Done. Commit data/ before deploying to Streamlit Cloud."
