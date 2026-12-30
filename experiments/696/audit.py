import importlib,sys,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.696.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
def check(row):
    i,j,x,y,G,stage,age,wire=m.world(row['k']);start=row['first']
    assert np.all(i!=j) and np.all(wire[stage==32]==2)
    eq(wire[start],wire[0]);eq(wire[stage>=34].sum(1)%2,1)
    assert not (wire[stage<32].sum(1)%2).any()
    H=np.load(m.here/'scores.npy')
    H=H[sum(len(r['wire']) for r in rows0[:row['k']]):][:len(stage)-start]
    eq(row['wire'],wire[start:])
    eq(np.array(row['choices'])[:,2].std(1),0)
    for l,mask in enumerate(m.masks(stage,age)):
        eq(row['cost'][2*l:2*l+2],H[mask[start:]].mean(0))
    for e in row['data']:
        t=e['t'];l=e['l'];g=e['g'];V=np.array(e['V']);a=np.arange(4)
        for v,w in zip('ijxy',[i,j,x,y]):eq(e[v],w[t,:,l])
        p=V[:,a[:,None],i[t]]*V[:,a[:,None],j[t]]*x[t]
        eq(e['p'],(1+p[:,:,l])/2);eq(e['goal'],G[g])
        truth=G@y[t];act=np.where(G@p>=0,1,-1)
        reg=abs(truth)-act*truth
        eq(e['act'],act[:,g,l]);eq(e['loss'],reg[:,g,l])
        eq(H[t-start],np.stack([np.square((1+p)/2-(y[t]>0)).mean((1,2)),reg.mean((1,2))]))
    return row['k']
rows0=json.loads((m.here/'results.json').read_text())
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([696,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

