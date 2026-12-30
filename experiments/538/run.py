from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r538.bridge import acquire,predict,bridge,vision
from pm7.integrated.r536.influence import choose
parent=importlib.import_module('experiments.536.run')
def world(k):
    r=np.random.default_rng([538,k]);_,clean,E,b,a,_=parent.world(k)
    U=r.normal(size=(2,8,4));U/=np.linalg.norm(U,axis=2,keepdims=True)
    effects=U[:,None]@E[None,:,:4].reshape(1,2,4,-1)
    y=clean.copy()
    for j,u in enumerate(b):
        t=j*4
        for i in range(1 if 576<=t<960 else 2):
            y[t+1+2*i]+=a[j]*effects[int(t>=576),i,u].reshape(28,28)
    return y,clean,effects,b,a
def evaluate(m,q):
    acts=choose(m.reshape(-1,8,28,28),q)
    scores=(acts*(q.reshape(len(q),-1)@m[-1].T)).sum(2)
    return acts,scores,scores[-1]-np.vstack([scores[:-1],np.zeros(len(q))])
def run(k):
    y,c,E,b,a=world(k);w,m=acquire(y,b,a)
    A,B=E[0];C,D=E[1]
    P=np.concatenate([predict(*m),np.stack([bridge(A,m[1],C),bridge(A,B,C),D])])
    q=np.concatenate([parent.questions(k,j) for j in (101,102)],1)
    acts,scores,loss=evaluate(P,q[1])
    short=evaluate(np.stack([m[2],C]),q[0])[2]
    effect=((np.vstack([P[:-1],np.zeros_like(D)[None]])-D)**2).mean((1,2))
    ids=960+np.arange(192).reshape(8,24)[:,3:23:4].ravel()
    models=[vision(y,k,b,a,w,v) for v in (P[0],P[2],np.zeros_like(D))]
    visual=np.stack([x[1][ids] for x in models],1)
    err=((visual-c[ids+1,None])**2).mean((2,3))
    ix=int(np.argmax(err[:,0]-err[:,1]));t=ids[ix]
    samples=[dict(l=int(l),q=q[1,l],choices=acts[:,l],scores=scores[:,l]) for l in [0,128,np.argmax(loss[0])]]
    return dict(seed=k,maps=P.reshape(-1,8,28,28),inputs=m.reshape(3,8,28,28),loss=loss,short=short,err=err,samples=samples,
        visual=dict(t=int(t),x=[z[t-1:t+1] for z,_ in models],out=visual[ix],target=c[t+1],cost=err[ix]),cost=[loss.mean(1),effect,err.mean(0),short.mean(1)],win=[loss[0].mean()<loss[j].mean() for j in (1,2)])
def estimate(rows):
    idx=np.random.default_rng([538,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=[np.array([r['cost'][i] for r in rows]) for i in range(4)]
    return dict(cost=[x.mean(0) for x in c],effects=[[stat(a-x[:,0]) for a in x.T] for x in c])
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
