"""Optional provenance check. The experiments run directly from digits.txt."""
import numpy as np,base64,zlib,json,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
def export(source):
    data=np.load(source);r=np.random.default_rng(525)
    used=set(np.ravel(json.loads((here.parent/'524/digits.txt').read_text())['indices']))
    pools=[r.permutation(np.setdiff1d(np.flatnonzero(data['y']==j),list(used))).tolist() for j in range(10)]
    ids=[]
    for k in range(12):
        ids.append([pools[int(r.integers(5))+(5 if 48<=i<88 else 0)].pop() for i in range(112)])
    x=np.rint(255*data['x'][ids]).astype(np.uint8)
    return json.dumps(dict(source='PM6 runs/r1/digits/digits.npz, MNIST 14x14',sha256=hashlib.sha256(source.read_bytes()).hexdigest(),indices=ids,labels=data['y'][ids].tolist(),pixels=base64.b85encode(zlib.compress(x.tobytes())).decode()))
def load():
    data=json.loads((here/'digits.txt').read_text())
    return np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,112,14,14),data
if __name__=='__main__':
    text=export(here.parents[2]/'pattern-machine-6/runs/r1/digits/digits.npz')
    p=here/'digits.txt'
    if p.exists():assert p.read_text()==text
    else:p.write_text(text)

