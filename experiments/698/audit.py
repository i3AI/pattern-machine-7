import importlib,sys,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.698.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
def check(row):
    k=row['k'];grp,mate,moved,role,(Z,Y),(X,T),G,stage=m.world(k)
    H=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    eq(grp[0]!=grp[1],moved);eq(moved[mate],moved)
    eq(mate[X[:,:,0]//4],X[:,:,1]//4)
    eq(row['cost'],m.summarize(H,moved[X[:,:,0]//4]))
    assert np.all((H[:,:,:16]>=0)&(H[:,:,:16]<=1))
    for e in row['data']:
        t,i,g=e['t'],e['i'],e['g'];z=X[t,i];y=T[t,i]
        eq(z,e['z']);eq(y,e['y']);eq(e['truth'],T[t,:,0])
        a=np.array(e['allp']);truth=G@T[t,:,0];act=np.where(a@G.T>=0,1,-1)
        eq(H[t],np.hstack([((a-T[t,:,0])**2)/4,abs(truth)-act*truth]))
        eq(e['act'],act[:,g]);eq(e['loss'],H[t,:,16+g])
        mu=np.array(e['mu']);w=np.array(e['w']);pool=np.clip(mu[0]+w@(y[1:]-mu[1:])/np.maximum(1,abs(w).sum(1)),-1,1);eq(e['pool'],pool)
        u=z[0]//4;log=row['log'][t];n=min(3,1+t//800)
        eq(e['p'],[pool[log[u]],pool[0],pool[log[32]],pool[log[(u+1)%32]],pool[:n].mean(),pool[3],mu[0],pool[4]])
        eq(e['p'],a[:,i])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([698,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

