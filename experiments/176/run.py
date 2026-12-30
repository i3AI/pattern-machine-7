from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'163/run.py'))
def cover(A,k):
    norms=(A*A).sum(1);ids=[int(((A-A.mean(0))**2).sum(1).argmin())];delta=np.full(len(A),np.inf)
    for _ in range(k-1):
        b=A[ids[-1]];delta=np.minimum(delta,norms+b@b-2*(A@b));ids.append(int(delta.argmax()))
    def dist(x,c):return (x*x).sum(1)[:,None]+(c*c).sum(1)-2*x@c.T
    G=np.eye(k)[dist(A,A[ids]).argmin(1)]
    return (G.T@A)/G.sum(0)[:,None]
def group(X,n,reverse=False):
    A=X/np.maximum(1e-12,np.linalg.norm(X,axis=1,keepdims=True))
    centers=np.zeros((128,X.shape[1]));count=np.zeros(128);k=0;hits=0;ids=[]
    for i in (reversed(range(n)) if reverse else range(n)):
        x=A[i];score=centers[:k]@x;b=score.argmax() if k else 0
        if not k or score[b]<.85:
            if k<128:b=k;k+=1;ids.append(i)
            else:hits+=1
        count[b]+=1;centers[b]+=(x-centers[b])/count[b]
    result=(A@centers[:k].T).argmax(1);kept=np.unique(result[:n])
    return (A@centers[kept].T).argmax(1),dict(hits=hits,initial=k,ids=ids,kept=kept,centers=centers[kept])
def plan(g,obs,u,test,true,goal,oracle,repeat,original):
    n=g.max()+1;c=np.zeros((n,2,n));np.add.at(c,(g[:-1],u,g[1:]),1)
    count=c.sum(2);q=np.zeros((n,2,32));np.add.at(q,(g[:-1],u),obs)
    q=np.where(count[:,:,None]>0,q/np.maximum(count[:,:,None],1),obs.mean(0))
    actual=goal;steps=[];m=np.arange(n);freq=np.eye(n)[test].mean(1)
    for h in range(6):
        if h:
            if repeat:
                j,_=group(a['prob'](c).reshape(len(c),-1),len(c));m=j[m]
                if j.max()+1==len(c):repeat=False
            else:j=np.arange(len(c))
            agg=a['pool'](c,j);q=a['prob'](agg)@v;c=a['compress'](agg,j)
        v=q.max(1);buttons=q.argmax(1);pi=freq@buttons[m]
        R=true@actual;actual=(1-pi)*R[:,0]+pi*R[:,1]
        steps.append(dict(match=(buttons[m[test]]==buttons[m[original]]).mean(),groups=len(v),regret=(oracle[h]-actual).mean(),reward=actual.mean(),mapping=m,q=q[:,:,0],press=buttons[m[test[:4,:3]],0],actual=actual[:4,0]))
    return dict(steps=steps,regret=steps[-1]['regret'],reward=steps[-1]['reward'],actions=sum(2*t['groups'] for t in steps))
def run(seed):
    N=64;K=32
    r=np.random.default_rng(seed);S=r.choice([-1.,1.],size=(64,80));u=r.integers(2,size=16384);z=[r.integers(64)]
    for b,e in zip(u,r.random(len(u))<.2):
        j=z[-1];z.append((2*j)%64+(j%2^int(b)^int(e)))
    z=np.array(z);true=np.zeros((64,2,64))
    for j in range(64):
        for b in [0,1]:
            for e in [0,1]:true[j,b,(2*j)%64+(j%2^b^e)]=[.8,.2][e]
    index=np.r_[z,np.repeat(np.arange(64),64)];X=r.normal(size=(len(index),96));X[:,:80]=.25*X[:,:80]+S[index];X[:,80:]*=3
    channels=r.choice(80,32,replace=False);sign=r.choice([-1,1],32);goal=S[:,channels]*sign
    oracle=[];v=goal
    for h in range(6):v=(true@v).max(1);oracle.append(v)
    out=dict(seed=seed,channel=channels[0],sign=sign[0],optimal=v[:4,0],inputs=X[len(z):].reshape(64,64,96)[:4,:3],models={},examples=[])
    train=X[:8193];sd=train.std(0);pred=[];weights=[];offsets=[];obs=X[1:len(z),channels]*sign
    for b in [0,1]:
        ids=np.where(u[:8192]==b)[0];x=train[ids];y=train[ids+1];p=x-x.mean(0)
        F=np.linalg.solve(p.T@p+100*np.eye(96),p.T@(y-y.mean(0)))
        weights.append(F/sd);offsets.append((y.mean(0)-x.mean(0)@F)/sd)
        pred.append((X-x.mean(0))@F+y.mean(0))
        j=ids[0];out['examples'].append(dict(action=b,input=X[j],output=pred[b][j],observed=X[j+1]))
    Y=np.hstack(pred)/np.tile(sd,2);initial,meta=group(Y,8193);n=initial.max()+1
    ids=np.arange(8192,16384);codes=initial[ids]
    def means(index,x):
        sums=np.zeros((n,x.shape[1]));np.add.at(sums,index,x)
        return sums/np.maximum(1,np.bincount(index,minlength=n)[:,None])
    F=means(codes,Y[ids]);O=np.hstack([means(codes[u[ids]==b],X[ids[u[ids]==b]+1]/sd) for b in [0,1]])
    def merge(A):
        ok=np.linalg.norm(A,axis=1)>0
        g=np.zeros(n,int);g[ok]=group(A[ok],ok.sum())[0];g[~ok]=g.max()+1+np.arange((~ok).sum())
        return g
    fm=merge(F);codes=fm[initial];g=codes[:len(z)];original=codes[len(z):].reshape(64,64)
    T=X[len(z):];W=np.hstack(weights);B=np.hstack(offsets);C=meta['centers'].T
    H=np.eye(fm.max()+1)[g[:8193]];H=H/H.sum(0)
    raw=train.T@H;normalized=(Y[:8193]/np.linalg.norm(Y[:8193],axis=1,keepdims=True)).T@H
    out.update(groups=len(raw.T),n=n,first=initial[len(z):].reshape(64,64)[:4,:3],lookup=fm)
    def nearest(scale):
        return raw/scale[:,None]**2,-.5*((raw/scale[:,None])**2).sum(0)
    for k,(matrix,offset) in dict(original=(None,None),fold=(W@C,B@C),direct=(W@normalized,B@normalized),raw=nearest(np.ones(96)),standard=nearest(sd)).items():
        if k=='original':
            yt=Y[len(z):];score=(yt/np.linalg.norm(yt,axis=1,keepdims=True))@C
            ops=96*192+192*n;storage=ops+192+n
        else:
            score=T@matrix+offset;ops=matrix.size;storage=ops+len(offset)+(n if k=='fold' else 0)
        pred=score.argmax(1)
        if k in ['original','fold']:pred=fm[pred]
        test=pred.reshape(64,64)
        result=plan(g,obs,u,test,true,goal,oracle,True,original)
        out['models'][k]=dict(ops=ops,storage=storage,match=(test==original).mean(),action=np.mean([v['match'] for v in result['steps']]),scores=score.reshape(64,64,-1)[:4,:3],codes=test[:4,:3],**result)
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(7800,7820)],default=lambda x:x.tolist(),allow_nan=False))
