import importlib,sys,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.681.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
def check(row):
    k=row['k'];x,slow,A,obs,T,w,ids=m.world(k)
    assert ids[:52480].max()<2304 and ids[52480:].min()>=2304
    for i in range(8):
        v=x[:,i]@w[i]
        prompt=np.convolve(v,np.ones(4)/2)[:len(v)]
        delayed=np.convolve(v,np.r_[np.zeros(9),np.ones(12)/np.sqrt(12)])[:len(v)]
        eq(T[:,i,0],np.where(slow[i]^(np.arange(len(v))>=26368),delayed,prompt))
    eq(T[:,:,1],np.roll(T[:,:,0],-1,1))
    H=np.load(m.here/'scores.npy')[k]
    eq(row['cost'],np.vstack([H[384:].mean(0),H[160:192].mean(0),H[352:384].mean(0)]))
    for c in row['data']['cases']:
        j=512+c['t']*136+c['j'];eq(c['truth'],T[j]);eq(c['x'],x[j])
        eq(c['target'],A[j,:,None]*np.stack([obs[j+2],obs[j+8]],1))
        terms=np.array(c['msg'])[...,None]*c['W']
        P=[np.where(np.array(c[key])[...,None],terms[0,:,:2],terms[0,:,2:]).sum(1) for key in ('direct','coin')]
        P=np.stack([*P,*terms.sum(2)]);eq(c['p'],P)
        score=(T[j]*c['goal']).sum();act=np.where((P*c['goal']).sum((1,2))>=0,1,-1)
        eq(c['act'],act);eq(c['loss'],abs(score)-act*score)
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([681,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

