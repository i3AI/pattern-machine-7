import json
from pathlib import Path
here=Path(__file__).resolve().parent
r=json.loads((here.parent/'488/results.json').read_text())
(here/'baseline_examples.json').write_text(json.dumps([dict(scores=[dict(samples=[dict(i=e['i'],slow=e['slow'],fast=e['fast']) for e in z['samples'][:11]]) for z in v['scores']]) for v in r]))
