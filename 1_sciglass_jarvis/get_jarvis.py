"""Save the JARVIS-DFT 3D crystals (jarvis-tools ``dft_3d``) to one JSON file.

The matching (match_jarvis.py) and the DFT input builder (prep_sciglass.py)
read this file. ``dft_3d`` is snapshot jdft_3d-9-24-2025 (93,902 crystals).

    python get_jarvis.py dft_3d.json
"""

import json
import sys

from jarvis.db.figshare import data

out = sys.argv[1] if len(sys.argv) > 1 else "dft_3d.json"
d = data("dft_3d")
json.dump(d, open(out, "w"))
print(f"wrote {len(d)} crystals to {out}")
