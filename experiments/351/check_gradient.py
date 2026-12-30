from pathlib import Path
import sys,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from pm7.teaching_v1 import Teaching
g=np.random.default_rng(15)
x,f,y=g.normal(size=(32,8)),g.normal(size=(32,2)),g.normal(size=32)
net=Teaching(35100,'Feedback')
parts=[net.encoder,net.reader]
def loss():return np.mean((net.forward(x,f)[2]-y)**2)/2
def grad(a):
    r=np.zeros_like(a)
    for i in np.ndindex(a.shape):
        v=a[i];a[i]=v+1e-5;u=loss();a[i]=v-1e-5;l=loss();a[i]=v
        r[i]=(u-l)/2e-5
    return r
expected=[grad(a) for a in parts]
cache=net.forward(x,f)
net.reader+=.3
before=[a.copy() for a in parts]
net.update(x,cache,y)
for a,b,c in zip(parts,before,expected):
    assert np.max(abs((b-a)/.08-c))<1e-8
print('Both delayed derivatives verified')
