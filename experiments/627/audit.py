from pathlib import Path
import sys,importlib
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
module=importlib.import_module("experiments.627.run")
from pm7.integrated.r627.credit import *
from concurrent.futures import ProcessPoolExecutor
import json
world,here=module.world,module.here
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-9)
def signal_test():
    rng=np.random.default_rng(63)
    W=rng.normal(size=(4,4));m=np.tanh(rng.normal(size=(20,4)))
    q=rng.choice([-1.,1.],size=m.shape);truth=rng.normal(size=m.shape)
    error=q@W-truth
    loss=lambda e:(e**2).mean(1)
    credit=np.stack([loss(error-q[:,i,None]*W[i])-loss(error) for i in range(4)],1)
    eq(update_signal(q,m,error,W,0),(q-m)*credit)
    eq(update_signal(q,m,error,W,1),(q-m)*np.roll(credit,10,axis=0))
    for j in range(4):
        a=error-q[:,j,None]*W[j]
        plus=loss(a)-loss(a+W[j]);minus=loss(a)-loss(a-W[j])
        eq(update_signal(q,m,error,W,3)[:,j],((1+m[:,j])*plus*(1-m[:,j])+(1-m[:,j])*minus*(-1-m[:,j]))/2)
def probe(k):
    y=4*(world(k)-.5);other=y.copy();other[104:]=-other[104:]
    normal=list(stream(y[:108],k));change=list(stream(other[:108],k))
    rng=np.random.default_rng([627,k]);W=[rng.normal(size=(n+1,4))/np.sqrt(n) for n in (8,32,64)]
    for idx,(t,p,x,L,U,_) in enumerate(normal[:-1]):
        for a,b in zip(p,change[idx][1]):eq(a,b)
        for a,b in zip(L+U,change[idx][3]+change[idx][4]):eq(a,b)
        a=rng.random((392,4));b=rng.random((49,4))
        def sample(x,w,u):return np.where(2*u<1+np.tanh(add(x)@w),1.,-1.)
        eq(L[2],sample(x.reshape(-1,8),W[0],a))
        eq(U[2],sample(L[2].reshape(49,32),W[1],b))
        eq(U[5],y[t-3:t+1].reshape(4,7,4,7,4).mean((2,4)).reshape(4,49).T)
        if idx==0:
            for u in L:eq(u,L[0])
            for u in U[:4]:eq(u,U[0])
            eq(U[4],sample(x,W[2],b))
        if idx not in (2,8,25):continue
        for h,delta in enumerate((1,2,5)):
            for j,z in enumerate(L if h==0 else U):
                n=z.shape[1]+1;G=np.eye(n);H=np.zeros((n,4))
                for step in range(idx-(delta==5)):
                    r=normal[step];u=add(r[3 if h==0 else 4][j])
                    val=low(y,r[0]) if h==0 else targets(y,r[0]+delta,4,sides if h==1 else corners).reshape(49,4)
                    scale=.98**(idx-(delta==5)-1-step)
                    G+=scale*u.T@u;H+=scale*u.T@val
                eq(add(z)@np.linalg.solve(G,H),p[h][j])
def check(k,row,saved):
    z=world(k);y=4*(z-.5);values=[];worst=-np.inf
    for t,p,x,L,U,F in stream(y,k):
        if t%24>=19:continue
        real=[low(z,t),targets(z,t+2,4,sides).reshape(49,4),targets(z,t+5,4,corners).reshape(49,4)]
        errors=[(u/4+.5-v)**2 for u,v in zip(p,real)]
        values.append(np.concatenate([e.mean((1,2)) for e in errors]))
        a=(errors[2][0]-errors[2][2]).mean(1)
        if t>=384 and a.max()>worst:worst=a.max();failure=(t,a.argmax())
        for s in row['samples']:
            if s['t']!=t:continue
            j=s['j'];assert np.isclose(a[j],a.max())
            eq(z[t-3:t+1],s['frames']);eq(z[t+5],s['future']);eq(x[j],s['x'])
            eq(s['child'],[v[8*j:8*j+8] for v in L]);eq(s['firstW'],F[0].W)
            for a1,b1 in zip(s['code'],U):eq(a1,b1[j])
            for a1,b1,u,v,i in zip(s['out'],p,s['target'],real,[8*j,j,j]):eq(a1,b1[:,i]/4+.5);eq(u,v[i])
    eq(saved,values);assert failure==(row['samples'][-1]['t'],row['samples'][-1]['j'])
    arr=saved.reshape(6,32,18).mean(1)
    d,w=arr[k%2::2],arr[1-k%2::2]
    eq(row['cost'],np.vstack([d,w,d[1:].mean(0),w[1:].mean(0)]))
if __name__=='__main__':
    signal_test();probe(0);probe(11)
    rows=json.load(open(here/'results.json'));scores=np.load(here/'scores.npy')
    assert len(rows)==len(scores)==12
    with ProcessPoolExecutor(3) as pool:list(pool.map(check,range(12),rows,scores))
    a=np.array([r['cost'] for r in rows])
    eq([r['win'] for r in rows],a[:,6:,11]<a[:,6:,13])
    idx=np.random.default_rng([627,2]).choice(12,(50000,12))
    for i,s in enumerate(json.load(open(here/'estimates.json'))):
        v=a[:,6+i]
        d=np.column_stack([v[:,j]-v[:,h] for h,l in [(0,4),(4,7),(11,7)] for j in range(h,h+l)]+[v[:,h]-v[:,h+3] for h in (0,4,11)])
        eq(s,np.stack([d.mean(0),*np.quantile(d[idx].mean(1),[.025,.975],axis=0),(d>0).sum(0),d.min(0),d.argmin(0)],1))
    print('627 verified credits, chronology, seed pairing, fits, samples, scores, bootstrap')
