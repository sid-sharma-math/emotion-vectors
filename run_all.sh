#!/usr/bin/env bash
# Full pipeline on one GPU (A100/H100 80GB or a 40-48GB card; 24GB works with smaller batches).
set -euo pipefail
D=${DATA_DIR:-data/llama31-8b-instruct}
python scripts/01_generate_stories.py --data_dir "$D"
python scripts/02_extract.py          --data_dir "$D"
python scripts/02b_readout_baseline.py --data_dir "$D"
python scripts/03_validate.py         --data_dir "$D"
python scripts/03b_tylenol.py         --data_dir "$D"
python scripts/03c_colon_readout.py   --data_dir "$D"
python scripts/04_steer_demo.py       --data_dir "$D" --n 1
python scripts/05_preference.py       --data_dir "$D" --mode scan  # then --mode main --layers <band from the scan>
python scripts/06_shutdown_scenario.py --data_dir "$D" --negative
