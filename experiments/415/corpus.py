from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.byte_bank_v1 import byte_bank
from pm7.phase_v1 import fit

def corpus(shuffle):
    folder=here.parent/'223'
    z=np.frombuffer((folder/'corpus.txt').read_bytes(),np.uint8).copy()
    sizes=json.loads((folder/'lengths.json').read_text())
    ends=np.cumsum(np.array(sizes)+1);ends[-1]-=1
    assert len(z)==ends[-1] and len(ends)==200
    rng=np.random.default_rng(12500)
    if shuffle:
        for i,n in zip([0,*ends[:-1]],sizes):z[i:i+n]=rng.permutation(z[i:i+n])
    return z,ends

