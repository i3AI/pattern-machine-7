import numpy as np,json,runpy
from pathlib import Path
here=Path(__file__).resolve().parent
alg=runpy.run_path(str(here.parent/'132/run.py'))
group,pool,calc,split,center=[alg[k] for k in ('group','pool','calc','split','center')]
def run(seed):
    n=32;r=np.random.default_rng(seed);t=r.permutation(np.arange(n)%2);t=t^t[0]
    alias=np.array([np.where(t==k)[0] for k in range(2)])
    keys=np.zeros(2051,int);keys[:3]=r.integers(n,size=3)
    X=np.lib.stride_tricks.sliding_window_view(keys,3);Y=keys[3:]
    D=np.zeros((4,n,n));U,W,R,H,B,G=np.zeros((6,8,n));s=0;sent=np.zeros(2048,int)
    weights=np.array([4,2,1]);powers=np.array([n*n,n,1]);live=[];samples=[]
    def codes():return split(np.concatenate([center(C) for C in D],1))
    def pred(i,g,x,stream=False):
        a=max(0,i-512)
        def refit(start):
            return np.bincount((g[X[start:i]]@weights)*n+Y[start:i],minlength=8*n).reshape(8,n)
        c=g[x]@weights;z=t[x]@weights
        truth=(.15+.7*(calc(z,False)[:,None]==t))*2/n
        methods=dict(repeat=U,current=U,wait=W,recent=R,short=H,bounded=B+refit(a),recode=refit(0),given=G)
        out={}
        for k,C in methods.items():
            assert C.sum()==dict(wait=max(0,i-1024),recent=min(i,1024),short=min(i,512)).get(k,i)
            inp=z if k=='given' else np.array([s]) if stream and k in ('repeat','wait','recent','short') else c
            u=group(C);p=pool(C,u)[inp]
            assert np.allclose(p.sum(1),1)
            out[k]=dict(tv=abs(p-truth).sum(1).mean()/2,inputs=inp[:16],labels=u[inp[:16]],outputs=p[:16])
        return dict(step=i+1,keys=x[:16],code=g,truth=truth[:16],models=out)
    for i in range(2048):
        g=codes();s=(s*2+g[keys[i+2]])%8;sent[i]=s
        if i%16==0:
            d=pred(i,g,X[i:i+1],True);live.append([m['tv'] for m in d['models'].values()])
            if i%256==0:samples.append(d)
        z=t[X[i]]@weights;v=alias[calc(z,False)^(r.random()<.15),r.integers(n//2)]
        if i>=512:B[g[X[i-512]]@weights,Y[i-512]]+=1
        for j in range(min(4,i+3)):D[j,keys[i+2-j],v]+=1
        Y[i]=v;U[s,v]+=1;G[z,v]+=1
        if i>=1024:W[s,v]+=1
        for C,length in [(R,1024),(H,512)]:
            C[s,v]+=1
            if i>=length:C[sent[i-length],Y[i-length]]-=1
    raw=np.indices((n,n,n)).reshape(3,-1).T
    ids=np.flatnonzero(~np.isin(np.arange(n**3),X[:-1]@powers)&np.isin(raw,np.unique(keys)).all(1))
    final=pred(2048,codes(),raw[r.choice(ids,2048,replace=False)])
    assert np.array_equal(W,R)
    return dict(seed=seed,classes=t,samples=samples,final=final,early=dict(zip(final['models'],np.mean(live[:64],0))),late=dict(zip(final['models'],np.mean(live[64:],0))))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(3500,3520)],default=lambda a:a.tolist()))
