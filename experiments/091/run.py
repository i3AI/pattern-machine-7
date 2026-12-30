from pathlib import Path
import importlib.util,json,math,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'089/run.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
T=m.T;train=np.arange(31,8184);test=np.arange(8192,T)
lags=np.stack(np.triu_indices(32,1),1)
lg={a:np.array([math.lgamma(i+a)-math.lgamma(a) for i in range(T+1)]) for a in [.5,1,3]}
def evidence(x,k):
    score=[];horiz=np.array([1,2,4,8])
    y=x[train[:,None]+horiz]
    for piece in np.array_split(lags,16):
        n=len(piece)
        code=(x[train-piece[:,0,None]]*k+x[train-piece[:,1,None]])+k*k*np.arange(n)[:,None]
        base=lg[k/2][np.bincount(code.ravel(),minlength=n*k*k)].reshape(n,-1).sum(1)
        scores=[]
        for v in y.T:
            counts=np.bincount((code*k+v).ravel(),minlength=n*k**3)
            scores.append(lg[.5][counts].reshape(n,-1).sum(1)-base)
        score.append(np.stack(scores,1))
    return np.vstack(score)
def trial(x,k):
    ev=evidence(x,k);y=x[test+4]
    a=np.r_[train,test]
    def count(i):
        j,h=lags[i];z=x[a-j]*k+x[a-h]
        c=np.bincount((z[:len(train)]*k+x[train+4]),minlength=k**3).reshape(-1,k)
        rows=int((c.sum(1)>0).sum())
        z=z[len(train):];p=np.zeros((len(test),k))
        for r in np.unique(z):
            cs=np.vstack([np.zeros(k),np.eye(k)[y[z==r]].cumsum(0)])
            ix=np.flatnonzero(z==r)
            p[ix]=cs[np.searchsorted(ix,ix-4,side='right')]+c[r]+.5
        return p/p.sum(1,keepdims=True),rows
    suffix=np.full((len(test),k),1/k);cost=0
    # Index every included origin by exact suffix. Include only matured labels.
    ids=np.zeros(len(a),int)
    for n in range(9):
        if n:ids=np.unique(ids*k+x[a-n+1],return_inverse=True)[1]
        cost+=len(set(ids[:len(train)]))
        order=np.argsort(ids,kind='stable');g=ids[order];starts=np.flatnonzero(np.r_[True,g[1:]!=g[:-1]])
        cs=np.vstack([np.zeros(k),np.eye(k)[x[a[order]+4]].cumsum(0)])
        end=np.arange(len(a))
        for lag in range(1,4):end[lag:]-=(g[lag:]==g[:-lag])&(a[order[lag:]]-a[order[:-lag]]<4)
        cnt=np.empty((len(a),k));cnt[order]=cs[end]-cs[starts[g]]
        cnt=cnt[len(train):];suffix=(8*suffix+cnt)/(8+cnt.sum(1,keepdims=True))
    out={}
    for name,j in dict(next=ev[:,0].argmax(),held=ev[:,[0,1,3]].sum(1).argmax(),joint=ev.sum(1).argmax(),direct=ev[:,2].argmax(),recent=0,suffix=None).items():
        p,c=(suffix,cost) if j is None else count(j)
        assert np.allclose(p.sum(1),1)
        out[name]=dict(lags=[] if j is None else lags[j].tolist(),entries=c,acc=(p.argmax(1)==y).mean(),loss=-np.log2(p[np.arange(len(y)),y]).mean(),
           brier=((p-np.eye(k)[y])**2).sum(1).mean(),outputs=p[:16].round(6).tolist())
    return dict(models=out,x=x[8192-31:8192+20].tolist())
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,**{w:trial(x,k) for w,x,k in m.streams(i)}) for i in range(1780,1800)]))
