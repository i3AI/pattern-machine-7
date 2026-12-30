import numpy as np,json
from pathlib import Path
H=np.arange(256)
nxt=(2*H[:,None]+np.arange(2))%256
def codes(Z):return np.unique(Z,axis=0,return_inverse=True)[1]
def tree(bit):
    z=bit[:,None]
    for _ in range(5):z=np.column_stack((bit,z[nxt[:,0]],z[nxt[:,1]]))
    assert z.shape==(256,63)
    return codes(z)
def refine(c):
    trace=[len(set(c))]
    for _ in range(9):
        b=codes(np.column_stack([c,c[nxt]]))
        if len(set(b))==trace[-1]:return c,trace
        c=b;trace.append(len(set(b)))
    raise ValueError
def kernel(c):
    _,ids=np.unique(c,return_index=True)
    T=c[nxt[ids]]
    bad=(T[c]!=c[nxt]).any(1)
    return T,np.isin(c,c[bad]).mean()
def rewards(c,split,y):
    members=(c[None,:]==c[:,None]).astype(float)
    cnt=split@members
    p=np.where(cnt,((split*y)@members)/np.maximum(cnt,1),.5)
    return (((p-y)**2)*(1-split)).sum()/22400,p
def world(seed):
    rng=np.random.default_rng(seed)
    words=rng.choice(32,2,replace=False)
    flag=np.isin(H%32,words).astype(int)
    truth=tree(flag)
    assert kernel(truth)[1]==0
    prob=.5+.4*flag
    x=np.zeros(69633,dtype=int);x[0]=rng.integers(256)
    for i,u in enumerate(rng.random(len(x)-1)):x[i+1]=(2*x[i]+(u<prob[x[i]]))%256
    labels=rng.integers(2,size=(100,256))
    split=(rng.random((100,256)).argsort(1)<32).astype(float)
    assert np.all(split.sum(1)==32)
    show=np.where(split[0]==0)[0][:5]
    out=[]
    for N in [4096,65536]:
        total=np.bincount(x[:N],minlength=256);on=np.bincount(x[:N],weights=x[1:N+1]%2,minlength=256)
        def pred(c):
            return (np.bincount(c,weights=on)+.5)/(np.bincount(c,weights=total)+1)
        bits=np.stack([pred(H%2**k)[H%2**k]>=.7 for k in range(1,9)])
        length=1+np.argmax(np.logical_and.accumulate((bits==bits[-1])[::-1],axis=0)[::-1],axis=0)
        short=codes(2**length+H%2**length)
        initial=codes(bits[-1].astype(int))
        final,trace=refine(initial)
        test=x[N:N+4096];y=x[N+1:N+4097]%2;rare=flag[test].astype(bool)
        indices=np.r_[0,1,2,3,np.where(rare)[0][:2]]
        models={}
        for k,c in dict(refined=final,initial=initial,raw=H,three=H%8,given=truth,suffix=short,tree=tree(initial)).items():
            T,conflict=kernel(c)
            f=pred(c)
            if k=='refined':
                assert conflict==0
                current=c[test[0]];p=[]
                for v in y:
                    p.append(f[current]);current=T[current,v]
                assert np.allclose(p,f[c[test]])
                p=np.array(p)
            else:p=f[c[test]]
            score,examples=rewards(c,split,labels[:,truth])
            null,_=rewards(c,split,labels)
            models[k]=dict(size=len(f),conflict=conflict,exact=int(np.array_equal(c[:,None]==c,truth[:,None]==truth)),
                error=((p-y)**2).mean(),distance=((p-prob[test])**2).mean(),rare=((p[rare]-prob[test[rare]])**2).mean(),
                transfer=score,null=null,bonus=examples[0,show].tolist(),samples=p[indices].tolist(),map=c.tolist())
        out.append(dict(n=N,models=models,trace=trace,history=test[indices].tolist(),actual=y[indices].tolist(),
            probability=prob[test[indices]].tolist(),rare=int(rare.sum())))
    return dict(seed=seed,words=words.tolist(),train=[[int(i),int(labels[0,truth[i]])] for i in np.where(split[0])[0]],
        query=show.tolist(),target=labels[0,truth[show]].tolist(),runs=out)
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([world(i) for i in range(1340,1360)]))
