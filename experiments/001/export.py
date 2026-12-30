"""Replay frozen training, validate each model before saving its demo state."""
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import run

folder = Path(__file__).parent
def export():
    saved = json.loads((folder/'results.json').read_text())
    models = []
    original = run.evaluate
    def capture(params, textures, binary):
        models.append(dict(params=[p.tolist() for p in params],
                           textures=textures[32:].tolist()))
        return original(params, textures, binary)
    with patch.object(run, 'evaluate', capture):
        for row in saved:
            computed = run.run(row['seed'], row['binary'])
            for key, value in computed.items():
                if isinstance(value, dict):
                    for m in value:
                        np.testing.assert_allclose(value[m], row[key][m], atol=1e-8)
                else:
                    np.testing.assert_allclose(value, row[key], atol=1e-8)
    (folder/'models.json').write_text(json.dumps(models, separators=(',',':')))
if __name__ == '__main__':
    export()
