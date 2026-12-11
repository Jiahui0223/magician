"""fig3_render.py with a third method: Seen2Map + visibility constraint (V3-T0-DV2, supplementary A3 records) after Seen2Map and
MAGICIAN (tf_0 / tf_1 / tf_2 in the output npz). Used for the v7 failure figure. Same arguments as fig3_render.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig3_render as F3  # noqa: E402

F3.METHODS = (("Seen2Map", "V3-T0-D1"), ("MAGICIAN", "MAG-B"), ("Seen2Map + visibility constraint", "V3-T0-DV2"))

if __name__ == "__main__":
    F3.main()
