"""Optional source verification; experiments use the frozen archive."""
import numpy as np,base64,zlib,json,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
def schedule(k):
    rng=np.random.default_rng([581,k]);cycle=rng.permutation(10)
    next_=np.empty(10,int);next_[cycle]=np.roll(cycle,-1)
    y=rng.integers(10,size=3072)
    for t in range(4,len(y)):
        p=next_[y[t-4]]
        y[t]=p if rng.random()<.8 else (p+rng.integers(1,10))%10
    return y,cycle
def export(source):
    used=np.concatenate([np.ravel(json.loads((here.parent/str(j)/'digits.txt').read_text())['indices']) for j in (524,525)])
    data=np.load(source);rng=np.random.default_rng(581);labels=data['y']
    pools=[rng.permutation(np.setdiff1d(np.flatnonzero(labels==j),used)).tolist() for j in range(10)]
    ids=np.array([[pools[j].pop() for j in schedule(k)[0]] for k in range(12)])
    x=np.rint(255*data['x'][ids]).astype(np.uint8)
    return json.dumps(dict(source='PM6 runs/r1/digits/digits.npz, MNIST 14x14',sha256=hashlib.sha256(source.read_bytes()).hexdigest(),indices=ids.tolist(),labels=labels[ids].tolist(),pixels=base64.b85encode(zlib.compress(x.tobytes())).decode()))
def load():
    d=json.loads((here/'digits.txt').read_text())
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,196),d
if __name__=='__main__':
    data=export(here.parents[2]/'pattern-machine-6/runs/r1/digits/digits.npz')
    path=here/'digits.txt'
    if path.exists():assert path.read_text()==data
    else:path.write_text(data)
