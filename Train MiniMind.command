#!/bin/bash
# Short training run (about 1 minute) on data/corpus.txt with held-out data/val.txt, then export to the app. Uses only Python 3 + NumPy, on CPU.
cd "$(dirname "$0")" || exit 1
if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 was not found. Install Python 3.9+ and try again."; read -r -p "Press Enter to close." _; exit 1
fi
if ! python3 -c "import numpy" >/dev/null 2>&1; then
  echo "NumPy is not installed for $(python3 --version)."
  echo "Install it yourself with:  python3 -m pip install --user -r requirements.txt"
  read -r -p "Press Enter to close." _; exit 1
fi
echo "Training MiniMind for up to 60 seconds (Ctrl-C stops early and still saves)..."
python3 -u -m minimind.train --config configs/small.json --steps 1200 --max_seconds 60 --out runs/quick || { echo "Training failed."; read -r -p "Press Enter to close." _; exit 1; }
python3 -m minimind.export --run runs/quick || { echo "Export failed."; read -r -p "Press Enter to close." _; exit 1; }
echo "Done. Open 'Start MiniMind.command' (or reload the page) to see the new run."
read -r -p "Press Enter to close." _
