from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'283/run.py'))
def ranks(x):
    order=x.argsort(kind='stable');y=x[order];t=np.arange(len(x))
    r=np.empty_like(t);r[order]=t-np.maximum.accumulate(np.where(np.r_[True,y[1:]!=y[:-1]],t,0))
    return r
def update(prev,k,y,b,check):
    ok=k>=0;q=prev.copy()
    n=ranks(k);hits=ranks(16*k+y)
    q[ok]=(hits[ok]+4*prev[ok])/(n[ok]+4)
    if check:
        for t in [1,b,b+80,len(k)-1]:
            if not ok[t]:continue
            ix=k[:t]==k[t]
            assert n[t]==ix.sum() and hits[t]==(y[:t][ix]==y[t]).sum()
    return q,np.array([np.sum(ok[:b]&(n[:b]==0)),np.sum(ok&(n==0))])
def run(seed):
    rng=np.random.default_rng(seed);M,_,_=base['base']['world'](rng)
    sensor=(M==np.arange(256)[:,None])@(1<<np.arange(4))
    N=131072;L=32768;A=rng.integers(4,size=N+2*L);x=np.empty(len(A)+1,int);x[0]=rng.integers(256)
    for i,c in enumerate(A):x[i+1]=M[x[i],c]
    Z=sensor[x];maps=[];codes=[Z[:-1]];z=Z
    for j in range(8):
        key=base['get'](z,A[j:])
        valid=(z[:-1]>=0)&(z[1:]>=0)
        mask=(valid[:-1]&valid[1:])[:N-j-1]
        f,size=base['fit'](key[:len(mask)][mask],A[j+1:N][mask],z[2:N-j+1][mask],int(z[:N-j+1].max())+1)
        z=np.where(valid,f(key),-1)
        codes.append(np.r_[np.full(j+1,-1,int),z[:-1]]);maps.append(size)
    models={};examples=N+L+np.arange(6)*4096
    for name in ['repeat','suffix','warm']:
        start=0 if name=='warm' else N+8
        y=Z[start+1:];b=N+L-start
        p,rows=update(np.full(len(y),1/16),A[start:],y,b,seed==28400)
        raw=np.zeros(len(A),dtype=np.int64)
        for j in range(9):
            if name=='repeat':key=codes[j]*4+A
            else:
                symbol=Z[:-1]*4+A
                raw[j:]+=symbol[:len(A)-j]<<(6*j)
                key=raw.copy();key[:j]=-1
            p,r=update(p,key[start:],y,b,seed==28400);rows+=r
            if j in [0,2,4,8]:
                assert np.all((p>0)&(p<=1))
                models[name+str(j+1)]=dict(loss=-np.log2(p[b:]).mean(),pred=p[examples-start],unknown=(key[N+L:]<0).mean(),counts=rows.copy(),maps=sum(maps[:j]) if name=='repeat' else 0,total=rows[-1]+(sum(maps[:j]) if name=='repeat' else 0))
    r=models['repeat9'];w=models['warm9']
    return dict(seed=seed,maps=maps,views=[Z[t-8:t+1] for t in examples],actions=[A[t-8:t+1] for t in examples],target=Z[examples+1],models=models,win=all(models[k]['loss']-r['loss']>=.02 for k in ['repeat3','suffix9']),memory=r['loss']<=w['loss']+.02 and r['total']<=w['total']/4)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(28400,28420)],default=lambda x:x.tolist(),allow_nan=False))
