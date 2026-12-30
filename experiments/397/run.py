from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.communication_v1 import learn,fit,updates

def run(seed):
    rng=np.random.default_rng(seed);n=8192
    state=rng.normal(size=(n,2));rho=np.array([.8,.97])
    for i in range(1,n):state[i]=rho*state[i-1]+np.sqrt(1-rho**2)*state[i]
    W=np.linalg.qr(rng.normal(size=(6,3)))[0]
    x=rng.normal(size=(n*16,6))
    y=((x@W)*np.repeat(np.column_stack([np.ones(n),state*[1,1.5]]),16,axis=0)).sum(1,keepdims=True)+rng.normal(0,.05,(len(x),1))
    q=rng.normal(size=(n,3))
    answers=q*np.column_stack([np.r_[0,state[:-1,0]],state])+rng.normal(0,.05,(n,3))
    base=x@fit(x[:16384],y[:16384])
    r=q[:,0:1]@fit(q[1:1024,:1],answers[1:1024,:1])
    g=updates(x,y-base).reshape(n,16,6).mean(1)
    remote=q[:,:1]*(answers[:,:1]-r)
    mean,U,T,S,L=learn(g[1024:3072],remote[1024:3072],rng)
    g-=mean
    X=np.column_stack([q[1:,0],q[:-1,1:]])
    Y=np.column_stack([answers[1:,0],answers[:-1,1:]])
    train=slice(3072,3328);test=slice(3328,n-1)
    models=[g@T,g@U[:,:1],g@S,g@U,g,state]
    weights=[];out=[]
    for k,m in enumerate(models):
        row=[];w=[]
        for j in range(3):
            z=g@L if k==3 and j==0 else m
            features=X[:,j,None]*np.column_stack([np.ones(n-1),z[:-1]])
            u=fit(features[train],Y[train,j])
            row.append(features[test]@u);w.append(u)
        out.append(np.stack(row,1));weights.append(w)
    pred=np.stack(out,1);loss=(pred-Y[test,None])**2
    score=loss.mean(0)
    gates=np.r_[score[0,:2]<=.7*np.minimum(score[1,:2],score[2,:2]),score[3,:2]<=1.25*score[0,:2]+.01,score[3,2]<=.7*score[0,2],score[3]<=1.25*score[4]+.01]
    def example(i):
        t=int(i+3328);sl=slice(t*16,(t+1)*16)
        return dict(t=t,inputs=x[sl],reading=y[sl,0],forecast=base[sl,0],remote=r[t+1,0],cmd=X[t],truth=Y[t],pred=pred[i],codes=[m[t] for m in models],sent=(g[t]@L),loss=loss[i])
    return dict(seed=seed,score=score,weights=weights,align=(np.column_stack([T,U,S,L]).T@W[:,1:])**2,examples=[example(i) for i in [0,100,800,loss[:,0,2].argmax(),loss[:,3,1].argmax()]],log=np.column_stack([X[test],Y[test],pred.reshape(len(pred),-1)]),gates=gates,passes=bool(gates[:2].all()),private=bool(gates[2:].all()))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(39700,39720)],default=lambda x:x.tolist(),allow_nan=False))
