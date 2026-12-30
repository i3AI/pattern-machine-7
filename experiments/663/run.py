from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r662.unit import Archive
from pm7.integrated.r663.unit import Stack,parameters
def world(k,w):
    r=np.random.default_rng([663,k,w]);n=256*264
    a=r.uniform(.12,.45,w//2);a[:2]=[.26,.33]
    h=r.normal(size=(n,w//2,2));s=h[:,:,0]+1j*h[:,:,1]
    s[1:]*=np.sqrt(1-.985**2);R=.985*np.exp(1j*a)
    for t in range(1,n):s[t]+=R*s[t-1]
    M=np.linalg.qr(r.normal(size=(w,w)))[0]
    x=np.stack([s.real,s.imag],2).reshape(n,w)@M+.06*r.normal(size=(n,w))
    p=np.arange(256)[:,None]*264+np.arange(256)
    return x[p],np.stack([s[p+d,j].real for j in range(2) for d in [2,8]],2),np.linalg.qr(r.normal(size=(w,4)))[0]
def metrics(p,y):
    e=(p-y[:,None])**2
    c=(p[:,:,2]>p[:,:,1]).astype(int)
    loss=np.maximum(y[:,1],y[:,2])[:,None]-np.where(c,y[:,2,None],y[:,1,None])
    return np.stack([e[:,:,:2].mean(2),e[:,:,2:].mean(2),loss],1),c
def trial(k,w):
    X,Y,_=world(k,w);par=parameters(k,w);u=[Stack(par,i) for i in range(8)];arc=Archive(w)
    trace=[];H=[];cases={}
    for t,(x,y) in enumerate(zip(X,Y)):
        r=t//128
        if t==128:
            ref=[m.matrix() for m in u]+[arc.W[:,:2].copy()]
            for m in u:m.lock()
        vals,p=zip(*(m.predict(x) for m in u))
        p=np.stack([*p,arc.predict(x)[1]],1)
        score,choice=metrics(p,y)
        before=np.stack([x@z for z in ref],1) if r else p[:,:,:2]
        drift=np.square(p[:,:,:2]-before).mean((0,2))
        frozen=np.square(before-y[:,None,:2]).mean((0,2))
        H.append(np.vstack([score.mean(0),drift,frozen]))
        for j in [0,int(np.argmax(score[:,2,0]))]:
            phase=t//64
            if phase not in cases or score[j,2,0]>cases[phase][0]:
                item=dict(t=t,j=j,x=x[j],z=[v[-1][j] for v in vals],lower=vals[0][1][j],p=p[j],y=y[j],before=before[j],choice=choice[j])
                cases[phase]=(score[j,2,0],item if phase not in cases else cases[phase][1],item)
        a=y[:,2*r:2*r+2]
        for i,m in enumerate(u):m.update(vals[i],a,p[:,i],r)
        arc.learn(x,r,a)
    return np.stack(H),[v for j in range(4) for v in cases[j][1:]]
def run(k):
    h,samples=zip(*(trial(k,w) for w in (24,96)));H=np.stack(h)
    cost=np.vstack([v[a:b].mean(0) for a,b in [(224,256),(96,128),(128,160)] for v in H])
    return dict(k=k,cost=cost,win=cost[:,0]<cost[:,1],samples=samples),H
def stats(rows):
    idx=np.random.default_rng([663,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

