import importlib,sys,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.691.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
def check(row):
    k=row['k'];D,G=m.streams(k);H=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    assert H.shape==(2,4,895,3,9) and np.isfinite(H).all()
    eq(row['cost'],np.stack([H[:,:,:64].mean(2),H[:,:,639:].mean(2)],2).reshape(-1,9))
    for a in range(2):
        for j,(V,X,R,C,Y) in enumerate((D[a][0],D[1-a][0],D[a][1],D[a][1])):
            assert (X[:,:,0]!=X[:,:,1]).all()
            eq(C,np.take_along_axis(V,X,2))
            for e in row['data'][a][j]:
                t,i,g=e['t'],e['i'],e['j'];p=np.array(e['p'])
                for key,val in dict(x=X[t,i],y=Y[t,i],h=R[t,i],actual=V[t,i],next=V[t+1,i],goal=G[g],f=.8*p).items():eq(e[key],val)
                action=np.where((.8*p)@G[g]>=0,1,-1);truth=V[t+1,i]@G[g]
                eq(e['action'],action);eq(e['loss'],abs(truth)-action*truth)
                rec=np.array(e['rec']);eq(rec[[0,1,2,4,5,6,7],:,3],Y[t,i]-rec[[0,1,2,4,5,6,7],:,0])
                eq(rec[3,:,3],Y[t,i])
                if t==0 and j==0:
                    x=X[t,i];P=m.Net(k).init+.1*np.eye(14)
                    eq(p[0],np.clip(P[:,x]@np.linalg.solve(P[x][:,x]+np.eye(2),Y[t,i]),-1,1))
            eq(row['data'][a][j][2]['loss'][0],max(row['data'][a][j][2]['loss'][0],0))
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([691,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

