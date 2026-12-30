import sys,importlib,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.650.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-9)
def check(r):
    k=r['k'];Z=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    g,refs,R,X,Y,I,law,_,M=m.source(k);eq(law,r['law'])
    live=np.random.default_rng([650,k,1]).integers(2,size=5632);live[1536:]=k%2
    a=k%2
    orders=np.random.default_rng([650,k,4]).random((2048,256)).argsort(1)
    for j,s in enumerate(r['samples']):
        t=s['t'];i=t-3584;d=a if j<4 else 1-a
        L,A,p,long,rank=map(np.array,s['cache'])
        order=orders[i];eq(s['order'],order)
        x=X[a,t];y=Y[a,t]
        if d==a:
            for jj,bb in enumerate([1,3,4]):
                eq(rank[[0,3,4][jj]],np.abs(((p[jj+1]-p[0])[s['idx']]*x).sum(1))*s['ok'])
        eq(rank[2],np.sum(x*x,1));eq(rank[1],0)
        state=np.array(s['st']).reshape(3,10,32,4)
        for b in range(5):
            J=sorted(order[64:],key=lambda v:-rank[b,v])[:8]
            eq(s['I'][b],J);eq(s['x'][b],x[J]);eq(s['y'][b],y[J])
            for ref in range(32):
                v=np.array(J)[L[ref,J]];q=x[v];z=y[v]
                loss=((p[:2,ref]@q.T-z)**2).sum(1)
                for l in (0,1):
                    h=2*b+l;sel=int(loss[1]<loss[0] and l==0)
                    assert s['w'][h][ref]==bool(sel)
                    def fit(pr,c):return np.linalg.solve(q.T@q+c*np.eye(4),q.T@z+c*pr)
                    now=.9*fit(p[sel,ref],4)+.1*fit(np.zeros(4),.04)
                    eq(state[:,h,ref],[now,now@A[sel,ref],now@long[ref]])
        for h,o in enumerate((0,1,8)):
            eq(s['target'][h],Y[d,t+o]);eq(s['q'][h],X[d,t+o])
            v=state[h] if d==a else (state[h].reshape(10,128)@s['T']).reshape(10,32,4)
            pred=(v[:,s['idx']]*X[d,t+o]).sum(2)*s['ok'];eq(pred,s['pred'][h])
            for group in range(4):
                panel=order[:64] if d==a and h==0 else order
                sites=panel[g[d,panel]==group]
                eq(Z[i,int(d!=a),h,group],np.r_[((pred[:,sites]-Y[d,t+o,sites])**2).sum(1),len(sites)])
    recent=np.array([len(set(law[t-8:t+1,1]))>1 for t in range(3584,5632)])
    for j in range(6):
        v=Z[:,j//3,j%3]
        eq(v[:,:,-1].sum(1),64 if j==0 else 256)
        for h,z in enumerate([v,v[:,1],v[:,2:],v[:,0],v[recent,1],v[~recent,1]]):
            total=z.reshape(-1,11).sum(0)
            eq(r['cost'][6*j+h],total[:-1]/total[-1])
    eq(r['win'],np.array(r['cost'])[:,0]<np.array(r['cost'])[:,3])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([650,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

