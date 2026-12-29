#!/bin/bash
# Opens the MiniMind Lab in your default browser (no server needed).
cd "$(dirname "$0")" || exit 1
if [ ! -f app/data/run.js ]; then
  echo "app/data/run.js is missing. Run 'Train MiniMind.command' first."
  read -r -p "Press Enter to close." _; exit 1
fi
open "app/index.html"
