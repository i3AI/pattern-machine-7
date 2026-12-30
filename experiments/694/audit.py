import importlib,sys,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.694.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
mglob=m
def check(row):
    k=row['k'];(V,X,R,C,Y),G,D,m,ids,conf=m0=mglob.streams(k)
    scores=np.load(mglob.here/'scores.npy')[k]
    assert np.all(abs(V)==1);eq(conf.sum(1)%2,np.arange(192)>=128)
    eq(row['mate'],m);eq(row['ids'],ids);eq(row['config'],conf)
    rel=ids==ids[m];assert rel.sum()==8
    eq(row['cost'],np.vstack([scores[:,a].mean((0,1)) for a in (rel,~rel,np.ones(16,bool))]))
    U=np.random.default_rng([694,k,5]).normal(0,.1,(16,4))
    for p in np.array(row['msg'][:128]):
        e=np.outer(p,p)-U@U.T;np.fill_diagonal(e,0);e[np.arange(16),m]=0
        g=np.einsum('ij,jk->ik',e,U)*.04
        U+=g/np.maximum(1,np.linalg.norm(g,axis=1,keepdims=True)/.15)
        U/=np.maximum(1,np.linalg.norm(U,axis=1,keepdims=True))
    eq(row['coords'],U);eq(row['W'],(U*U[m]).sum(1))
    eq(scores[:,:,1-1,1],scores[:,:,0,6])
    for e in row['data']:
        t,i,j=e['t'],e['i'],e['j'];x=X[t,i];y=Y[t,i];q=np.array(e['use'])
        eq([e['actual'],e['next']],V[t:t+2,i]);eq(x,e['x']);eq(y,e['y'])
        eq(q[0],.5+.5*row['W'][i]*row['msg'][t//14][m[i]])
        eq(q[8],int((2*D[t,i]-1)*row['orient']>0))
        for l,w in enumerate(q):
            P=np.tensordot([1-w,w],row['M'],1)+.1*np.eye(14)
            z=np.clip(P[:,x]@np.linalg.solve(P[x][:,x]+np.diag(e['R']),y),-1,1)
            eq(e['p'][l],z);eq(e['f'][l],.8*z)
        z=np.array(e['p'])
        eq(scores[t//14-128,i,0],np.delete((z-V[t,i])**2,x,1).mean(1))
        v=V[t+1,i]@G[j];eq(e['goal'],G[j]);eq(e['loss'],abs(v)-np.where(z@G[j]>=0,1,-1)*v)
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([694,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

