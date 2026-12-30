from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'243/run.py'))
def process(seed):
    r=np.random.default_rng(seed);n=65536
    r.random(n);r.random(n);r.choice([-1,1]);r.random(n);r.integers(5)
    bits=np.repeat(r.permutation(45)%2,2)
    P=np.zeros((90,90))
    for i in range(90):
        b,d=divmod(i,2);region,u=divmod(b,9);mode,ph=divmod(u,3)
        if ph!=2:P[i,i+2]=1;continue
        P[i,i-4]=.65
        j=((mode+1)%3)*6+d;offset=region*18
        if mode!=2:P[i,offset+j]=.35;continue
        P[i,offset+j]=.35*.7
        for nd,chance in [(d,.9),(1-d,.1)]:
            P[i,((region+2*nd-1)%5)*18+nd]=.35*.3*chance
    assert np.allclose(P.sum(0),1) and np.allclose(P.sum(1),1)
    H=np.ones((1,90))/90
    for _ in range(8):
        H=np.stack([H*(1-bits),H*bits],axis=1).reshape(-1,90)@P
    w=H.sum(1);J=H@np.column_stack([bits,np.linalg.matrix_power(P,3)@bits])
    assert np.allclose(J.sum(0),bits.mean()) and np.isclose(w.sum(),1)
    return w,np.minimum(J,w[:,None])
def entropy(w,j):
    return -j*np.log2(np.maximum(j,1e-300)/np.maximum(w,1e-300))-(w-j)*np.log2(np.maximum(w-j,1e-300)/np.maximum(w,1e-300))
def reduce(w,j,g):
    return np.bincount(g,weights=w),np.bincount(g,weights=j)
def optimum(w,j,g):
    u,v=reduce(w,j,g);idx=np.flatnonzero(u>0);ix=idx[np.argsort(v[idx]/u[idx],kind='stable')]
    n=len(ix);W=np.r_[0,np.cumsum(u[ix])];V=np.r_[0,np.cumsum(v[ix])]
    width=np.maximum(W[None,:]-W[:,None],0);mass=np.clip(V[None,:]-V[:,None],0,width)
    cost=entropy(width,mass);cost[np.tril_indices(n+1)]=np.inf
    dp=np.full(n+1,np.inf);dp[0]=0;prev=[]
    for h in range(min(n,4)):
        C=dp[:,None]+cost;prev.append(C.argmin(0));dp=C.min(0)
    stop=n;labels=np.zeros(len(u),int)
    for k in reversed(range(len(prev))):
        start=prev[k][stop];labels[ix[start:stop]]=k;stop=start
    assert stop==0
    U,V=reduce(w,j,labels[g]);assert abs(entropy(U,np.minimum(U,V)).sum()-dp[n])<1e-10
    return labels[g]
def run(seed,old):
    z=dict(a['streams'](seed))['cycle'];r=a['run'](z,seed)
    assert np.array_equal(old['inputs'],r['inputs']) and np.array_equal(old['truth'],r['truth'])
    for k in ['low','upper']:assert np.array_equal(old[k],r[k])
    for k,m in r['models'].items():assert np.allclose(m['prob'],old['models'][k]['prob'])
    x,v,_=a['words'](z[:12288]);q,_,y=a['words'](z[12288:16384]);I=np.arange(256)
    low=r['low'];pair=low[I//16]*4+low[I%16];G=dict(raw8=I,raw4=I%16,last=low[I%16],pair=pair,repeat=r['upper'][pair],direct=a['fit'](x,v,256)[0])
    w,J=process(seed);models={}
    for k in [*G,'best','bestPair']:
        data=[]
        for d,j in enumerate(J.T):
            g=G[k] if k in G else optimum(w,j,pair if k=='bestPair' else I)
            u,b=reduce(w,j,g);b=np.minimum(u,b);pr=np.divide(b,u,out=np.full_like(u,.5),where=u>0)
            loss=entropy(u,b).sum()
            if k in G:
                n=np.bincount(g[q],minlength=len(u));hits=np.bincount(g[q],weights=y[:,d],minlength=len(u));p=(hits+.5)/(n+1)
                assert np.allclose(p[g[r['inputs']]],np.array(old['models'][k]['prob'])[:,d])
                learned=(-b*np.log2(p)-(u-b)*np.log2(1-p)).sum()
                assert learned>=loss-1e-10
            else:p=pr;learned=None
            data.append(dict(bits=loss,calibrated=learned,prob=pr[g[r['inputs']]],observed=p[g[r['inputs']]],codes=g[r['inputs']]))
        models[k]=data
    for d in range(2):
        L={k:m[d]['bits'] for k,m in models.items()}
        assert L['raw8']<=L['best']+1e-10 and L['best']<=L['bestPair']+1e-10 and L['bestPair']<=L['repeat']+1e-10 and L['pair']<=L['bestPair']+1e-10 and L['best']<=L['direct']+1e-10
    return dict(seed=seed,inputs=r['inputs'],truth=r['truth'],models=models,support=int((w>0).sum()))
if __name__=='__main__':
    old=json.loads((here.parent/'243/results.json').read_text())
    rows=[run(o['seed'],o['cycle']) for o in old]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))

