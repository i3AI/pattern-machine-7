import importlib,sys,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.688.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
def check(row):
    k=row['k'];H=np.load(m.here/'scores.npy')[k]
    assert np.isfinite(H).all()
    eq(H[:,:,0]*256,H[:,:,1]+H[:,:,2]);eq(H[:,:,3]+H[:,:,4],256)
    eq(row['cost'],m.summarize(H,k))
    def mix(x,l):return x*l/(x*l+(1-x)*(1-l))
    for a,streams in enumerate(m.world(k)):
        for j,blocks in enumerate(streams):
            c,b,l,h,y,r,v,flip=map(np.stack,zip(*blocks))
            assert set(((c+b)%4).flat)==set(([1,2,3] if a<2 else [1,2]) if j==0 else [0] if j==1 else [3])
            assert not (flip&~r).any()
            start=[0,192,224][j]
            eq(flip.sum((1,2)),H[a,start:start+len(blocks),3,0])
            if not j:continue
            for e in row['data'][a][j-1]:
                t,i,z=e['t'],e['i'],e['j']
                eq(e['input'],[q[i,z] for q in blocks[t]])
                U,A,B,R,P,Q,O,V=np.array(e['features'])
                eq(R[[0,1,3,4,5]],[row['rates'][a][start+t],.2,float(i%8==0),r[t,i,z],v[t,i,z]])
                eq(Q,U*R+P*(1-R));eq(V,Q*A+(1-Q)*B)
                f,g=(A,B) if y[t,i,z]>0 else (1-A,1-B)
                eq(O,Q*f/(Q*f+(1-Q)*g))
                L=e['pred'][7]
                eq(e['pred'],[*mix(V,L),mix(U[0]*A[0]+(1-U[0])*B[0],L),L,(V[0]+L)/2,mix(e['last'],L)])
    return k
def exhaustive():
    data=next(m.world(0))[0][0]
    net=m.Net(0);c,b,l,h,y=[v[:,0] for v in data[:5]]
    P,A,D=net.M[:,0]/net.N[:,0]
    bits=(np.arange(65536)[:,None]>>np.arange(16))%2
    refresh=.2*np.where(bits,P[c],1-P[c])
    prob=refresh+.8*np.c_[np.full(len(bits),.5),bits[:,1:]==bits[:,:-1]]
    w=np.where(bits,A[b],D[b]);w=(prob*np.where(y>0,w,1-w)).prod(1);w/=w.sum()
    # Replicate lane zero to compare smoothed expected counts to exact enumeration.
    net.block(tuple(np.repeat(v[:,:1],16,axis=1) for v in data),True)
    eq(net.h[0],.16+.2*(w@(refresh/prob)).mean())
    eq(net.N[1,0]-2,np.bincount(b,16*(w@bits),24))
if __name__=='__main__':
    exhaustive()
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([688,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

