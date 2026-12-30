import importlib,sys,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.690.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
def check(row):
    k=row['k'];H=np.load(m.here/'scores.npy')[k]
    for d,n in enumerate([24,192]):
        X,Y,mate,flip,tests=m.world(k,n);data=row['data'][d]
        assert not ((X[1:]==X[:-1])|(X[1:]==mate[X[:-1]])).any()
        assert flip.sum()==n//4 and (mate[mate]==np.arange(n)).all()
        eq(data['mate'],mate);eq(data['flip'],flip)
        mask=flip|flip[mate]
        for j,(x,y,true) in enumerate(tests):
            z=data['records'][j];v=np.array(z['v']);w=np.array(z['w'])
            eq(w[:4],np.einsum('mni,mni->mn',v,v[:,mate]));eq(w[4],0);eq(w[5],true)
            eq(v[1,:,1],0);eq(v[3],data['records'][0]['v'][3]);eq(z['x'],x[0]);eq(z['y'],y[0])
            pred=(1+w*x[0])/2;eq(pred,z['p'])
            err=np.stack([((x*w[i]-y)**2).mean(0)/4 for i in range(6)])
            exact=(1+true)/2*((1-w)/2)**2+(1-true)/2*((1+w)/2)**2
            eq(z['error'],err);eq(H[j,:,:,24*d:24*d+n],np.stack([err,exact]))
            start=12*d+4*j;eq(row['cost'][start:start+4],np.stack([err.mean(1),err[:,mask].mean(1),err[:,~mask].mean(1),exact.mean(1)]))
        eq(data['records'][0]['v'],data['records'][1]['v'])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([690,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

