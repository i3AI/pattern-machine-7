import importlib,sys,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.689.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
def check(row):
    k=row['k'];H=np.load(m.here/'scores.npy')[k]
    eq(row['cost'],H.mean((0,1)));eq(H[:,:,:,6],.25)
    for j,d in enumerate(row['data']):
        src,(X,Y,T,Z)=m.world(k,j)
        assert np.all(src[T]==src[X]) and np.all(X!=T)
        assert not (X[:256,:,None,:]==T[:256,None,:,:]).any()
        W=np.array(d['w']);eq(W.sum(1),1);eq(src,d['src'])
        a=(W.argmax(1)==src).mean(1);eq(d['acc'],np.maximum(a,1-a))
        for e in d['examples']:
            idx=e['block'],e['t'],e['lane']
            eq([e[h] for h in ['x','y','target','truth']],[v[idx] for v in (X,Y,T,Z)])
            p,w,r,post,u,s=np.array(e['V'])
            eq(w,W[:,:,e['x']]);eq(u,W[:,:,e['target']])
            like=(1+p*r*e['y'])/2
            a=w*like;a/=a.sum(1,keepdims=True)
            corr=(p+r*e['y'])/(2*like)
            eq(post,a*corr+(1-a)*p)
            eq(e['p'][:6],((1+post*s)*u).sum(1)/2)
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([689,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

