from pathlib import Path
import numpy as np,json
def window(x,h):
    return np.stack([np.roll(x,i,axis=1) for i in range(-h,h+1)],2)
def future(x,k):
    for _ in range(k):x=(window(x,1).sum(2)>=2).astype(int)
    return x
def indices(w):
    return w@(2**np.arange(w.shape[-1]))
def learn(x,k,rng):
    h=8 if k==1 else 16
    d=2*k+1
    t=[rng.normal(size=(d,h))*(2/d)**.5,np.zeros(h),rng.normal(size=(h,1))/np.sqrt(h),np.zeros(1)]
    m,s=[[np.zeros_like(a) for a in t] for _ in range(2)]
    count,yes=np.zeros((2,2**d))
    def predict(w):
        a=np.maximum(0,(2*w-1)@t[0]+t[1])
        return 1/(1+np.exp(-(a@t[2]+t[3]))),a
    losses=np.zeros(2)
    for j,u in enumerate(np.split(x,32),1):
        w=window(u,k).reshape(-1,d)
        y=future(u,k).reshape(-1,1)
        q,a=predict(w)
        ix=indices(w)
        losses+=np.array([np.mean((q-y)**2),np.mean(((yes[ix]+.5)/(count[ix]+1)-y[:,0])**2)])/32
        count+=np.bincount(ix,minlength=len(count))
        yes+=np.bincount(ix,weights=y[:,0],minlength=len(count))
        g=(q-y)/len(w)
        da=(g@t[2].T)*(a>0)
        for l,v in enumerate([(2*w-1).T@da,da.sum(0),a.T@g,g.sum(0)]):
            m[l]=.9*m[l]+.1*v
            s[l]=.999*s[l]+.001*v*v
            t[l]-=.03*m[l]/(1-.9**j)/(np.sqrt(s[l]/(1-.999**j))+1e-8)
    allw=(np.arange(2**d)[:,None]>>np.arange(d))%2
    truth=future(np.pad(allw,((0,0),(k,k))),k)[:,2*k]
    probs=[predict(allw)[0][:,0],np.divide(yes,count,out=np.full_like(count,.5),where=count>0)]
    return count,truth,probs,losses
def run(seed):
    rng=np.random.default_rng(seed)
    a=rng.integers(2,size=(1100,24))
    b=a.copy()
    b[np.arange(len(b)),rng.integers(24,size=len(b))]^=1
    ok=lambda x:(x!=np.roll(x,6,axis=1)).any(1)
    pair=np.stack([a,b],1)[ok(a)&ok(b)][:1024]
    x=pair.reshape(2048,24)
    final=future(x,4)
    diff=(final[::2]!=final[1::2]).sum(1)
    same=diff==0
    demo=np.concatenate([np.flatnonzero(diff==0)[:3],np.flatnonzero(diff==1)[:3],np.flatnonzero(diff>1)[:3]])
    _,idx=np.unique(final,axis=0,return_inverse=True)
    y=rng.integers(2,size=idx.max()+1)[idx].reshape(-1,2)
    def show(z):return [''.join(map(str,row)) for row in z.reshape(1024,2,24)[demo].reshape(-1,24)]
    out=dict(seed=seed,inputs=show(x),targets=show(final),labels=y[demo].tolist(),same=int(same.sum()),single=int((diff==1).sum()),models={})
    fresh=rng.integers(2,size=(280,24))
    fresh=fresh[~np.isin(indices(fresh),indices(x))][:256]
    for mode,train in [('period',np.tile(rng.integers(2,size=(256,6)),(1,4))),('free',fresh)]:
        for k in [1,4]:
            count,truth,probs,loss=learn(train,k,np.random.default_rng(seed*10+k))
            for l,p in enumerate(probs):
                pred=x
                trace=[]
                for _ in range(4//k):
                    pred=(p[indices(window(pred,k))]>.5).astype(int)
                    trace.append(show(pred))
                match=(pred[::2]==pred[1::2]).all(1)
                err=(np.where(match,y[:,0],.5)-y[:,1])**2
                mistakes=(p>.5)!=truth
                out['models'][mode+str(k)+str(l)]=dict(acc=(pred==final).all(1).mean(),cell=(pred==final).mean(),
                    stable=match[same].mean(),changed=(~match[~same]).mean(),single=(~match[diff==1]).mean(),
                    error=err.mean(),sameError=err[same].mean(),diffError=err[~same].mean(),seen=int((count>0).sum()),
                    wrong=int(mistakes.sum()),wrongSeen=int((mistakes&(count>0)).sum()),loss=loss[l],trace=trace)
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(800,820)]))
