"""Exploratory paired estimates. No model fitting or new decision criteria."""
from pathlib import Path
import numpy as np,json
root=Path(__file__).resolve().parents[2]
def read(i):
    r=json.loads((root/f'experiments/{i}/results.json').read_text())
    assert [x['seed'] for x in r]==list(range(43200,43220))
    return r
idx=np.random.default_rng(485).integers(0,20,(50000,20))
def show(name,d):
    lo,hi=np.percentile(d[idx].mean(1),[2.5,97.5])
    print(f'{name:45} {d.mean():6.2f} [{lo:6.2f}, {hi:6.2f}] {(d>0).sum():2}/20 positive')
def effect(name,a,b):show(name,100*(1-a/b))
r=read(484)
for j,key in enumerate(['motion','code']):
    a=np.array([x['tail'][0][j+2][0] for x in r])
    effect('484 Local vs Average immediate '+key,a[:,0],a[:,1])
    q=np.array([x['q'][j] for x in r])
    for z,name in [(6,'Constant'),(1,'History 4'),(4,'Full history')]:effect('484 Forecast 4 vs '+name+' '+key,q[:,0],q[:,z])
for n in [483,485]:
    r=read(n);l=np.array([x['life'] for x in r])
    for j,key in enumerate(['motion','code']):
        a=l[:,0,j,1]
        for z,name in ([(1,'Fast'),(3,'Late'),(4,'Flat'),(5,'Current')] if n==483 else [(1,'Late'),(2,'Broken'),(3,'Pair'),(5,'Flat'),(6,'Current')]):
            effect(str(n)+' corrected vs '+name+' '+key,a[:,0],a[:,z])
        g=1-l[:,:,j,0,0]/l[:,:,j,0,5 if n==483 else 6]
        show(str(n)+' ordered advantage pp '+key,100*(g[:,0]-g[:,1]))
