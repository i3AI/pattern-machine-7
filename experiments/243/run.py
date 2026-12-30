from pathlib import Path
import numpy as np,runpy,json
here=Path(__file__).resolve().parent
p=runpy.run_path(str(here.parent/'240/run.py'));a=p['a']
def streams(seed):
    N=20480
    yield 'road',a['stream'](seed,length=N)[0][:N,0].astype(int)
    r=np.random.default_rng(seed);z=r.integers(4);stock=[]
    for u in r.integers(2,size=N):
        stock.append(int(z==3));z=np.clip(z+1-2*u,0,3)
    yield 'stock',np.array(stock)
    r=np.random.default_rng(seed);n=65536;ix=np.arange(n)
    depart=(ix%3==0)&(r.random(n)<.35);depart[0]=False
    local=np.cumsum(depart)%3
    event=depart&(local==0)&(r.random(n)<.3)
    direction=r.choice([-1,1])*np.cumprod(np.where(event&(r.random(n)<.1),-1,1))
    region=(r.integers(5)+np.cumsum(direction*event))%5
    perm=r.permutation(45);z=perm[9*region+3*local+ix%3]
    yield 'cycle',z[:N]%2
    i=(seed-14300)*N;text=(here.parent/'223/corpus.txt').read_bytes()[i:i+N]
    assert len(text)==N
    yield 'space',(np.frombuffer(text,np.uint8)==32).astype(int)
def words(z):
    w=np.lib.stride_tricks.sliding_window_view(z,12)
    return w[:,:8]@(2**np.arange(7,-1,-1)),w[:,8:11]@[4,2,1],w[:,[8,11]]
def fit(x,v,n):
    ids,ix=np.unique(x,return_inverse=True)
    C=np.bincount(8*ix+v,minlength=8*len(ids)).reshape(-1,8)
    features=(C+.125)/(C.sum(1,keepdims=True)+1)
    groups=p['group'](ix,features,min(4,len(ids)))
    j=np.array([min(range(len(ids)),key=lambda j:int(i^ids[j]).bit_count()) for i in range(n)])
    return groups[j],len(ids)
def score(x,y,t,truth,b=None,L=None):
    if b is None:
        out=np.full((len(t),2),.5);entries=0
        for h in range(L+1):
            q=x%(2**h);u=t%(2**h);n=np.bincount(q,minlength=2**h);entries+=len(n)
            hits=np.column_stack([np.bincount(q,weights=v,minlength=len(n)) for v in y.T])
            out=(hits[u]+4*out)/(n[u,None]+4)
    else:
        q=b[x];u=b[t];n=np.bincount(q,minlength=b.max()+1);entries=len(n)
        hits=np.column_stack([np.bincount(q,weights=v,minlength=len(n)) for v in y.T])
        out=(hits[u]+.5)/(n[u,None]+1)
    assert np.all((out>0)&(out<1))
    return dict(bits=-np.log2(np.where(truth,out,1-out)).mean(0),mse=((out-truth)**2).mean(0),prob=out[:16],state=u[:16],entries=2*entries)
def run(z,seed):
    x,v,_=words(z[:12288]);q,_,y=words(z[12288:16384]);t,_,truth=words(z[16384:])
    I=np.arange(256);low,n=fit(x%16,v,16);sh=np.random.default_rng(seed+80000).permutation(low)
    pair=lambda b:b[I//16]*4+b[I%16]
    A=pair(low);S=pair(sh)
    upper,m=fit(A[x],v,16);direct,d=fit(x,v,256);random,_=fit(S[x],v,16)
    models={k:score(q,y,t,truth,b) for k,b in dict(repeat=upper[A],direct=direct,last=low[I%16],raw4=I%16,raw8=I,pair=A,shuffled=random[S]).items()}
    models['suffix']=score(q,y,t,truth,L=8);models['short']=score(q,y,t,truth,L=4)
    B={k:a['bits'] for k,a in models.items()}
    passed=bool(np.all(B['repeat']<=np.minimum(B['direct'],B['suffix'])+.01) and B['repeat'][1]+.01<=min(B['last'][1],B['shuffled'][1]))
    return dict(models=models,inputs=t[:16],truth=truth[:16],low=low,upper=upper,shuffled=sh,widths=[n,m,d],needed=bool(B['suffix'][1]+.01<=B['raw4'][1]),passed=passed)
if __name__=='__main__':
    rows=[dict(seed=s,**{k:run(z,s) for k,z in streams(s)}) for s in range(14300,14320)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))

