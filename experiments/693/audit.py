import importlib,sys,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.693.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
def check(row):
    k=row['k'];(V,X,R,C,Y),G,D,A=m.streams(k)
    H=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    assert H.shape==(895,16,3,7) and np.isfinite(H).all()
    eq(C,np.take_along_axis(V,X,2));eq(row['domain'],D[1792:-1,0])
    age=np.zeros(16)
    for j in range(1,len(D)):
        age=(age+1)*(D[j]==D[j-1])
        assert np.array_equal(age,A[j])
    d=D[1792:-1];a=A[1792:-1]
    for i,b in enumerate([a>=0,a<4,(a>=4)&(a<16),a>=16,d==0,d==1]):
        assert b.sum()==row['counts'][i]>0
        eq(H[b].mean(0),row['cost'][3*i:3*i+3])
    for e in row['data']:
        t,i,g=e['t'],e['i'],e['j'];p=np.array(e['p'])
        for key,val in dict(x=X[t,i],y=Y[t,i],h=R[t,i],actual=V[t,i],next=V[t+1,i],goal=G[g],f=.8*p).items():eq(e[key],val)
        action=np.where((.8*p)@G[g]>=0,1,-1);truth=V[t+1,i]@G[g]
        eq(e['action'],action);eq(e['loss'],abs(truth)-action*truth)
        eq(e['use'][4],D[t,i]);eq(e['use'][6],int(not np.all(abs(C[t-8:t,i])==1)))
        score=V[t+1,i]@G.T
        eq(H[t-1792,i],np.stack([np.delete((V[t,i]-p)**2,X[t,i],axis=1).mean(1),((V[t+1,i]-.8*p)**2).mean(1),(abs(score)-np.where(p@G.T>=0,1,-1)*score).mean(1)]))
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([693,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

