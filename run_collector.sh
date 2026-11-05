#!/bin/bash
# Called by launchd every 4 hours. Loads API keys from .env and runs one collection.
cd "$(dirname "$0")"
set -a; source ./.env; set +a
mkdir -p data
./.venv/bin/python collector.py --images --check-budget 700 >> data/collector.log 2>&1
