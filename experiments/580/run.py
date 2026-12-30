from pathlib import Path
import json,sys,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r580.change import maps,read,trace,fit
old=importlib.import_module('experiments.579.run')
spans=[(768,1024),(2304,2560),(2816,3072),(3072,3584),(3584,4096)]
def world(k,d):
    A,B,U,V,z,_,qs=old.world(k,d)
    theta=np.clip((np.arange(len(A))-1024)/1280,0,1)*np.pi/2
    w=(B[:,::2]+1j*B[:,1::2])*np.exp(1j*theta[:,None])
    rotated=np.stack([w.real,w.imag],-1).reshape(B.shape)
    return A,B,U,V,z,qs,rotated
def run(k,d):
    A,B,U,V,z,qs,R=world(k,d)
    rng=np.random.default_rng([580,k,d])
    codes=np.zeros((5,len(A),8));over=[];translation=[]
    for t,P,S in maps(A[:3072],R[:3072]):
        over.append(((U[:8]@P)**2).sum((1,2))/8)
        if t<3072:codes[:4,t:t+32]=A[t:t+32]@P
    codes[:4,3072:3584]=R[3072:3584]@S
    codes[:4,3584:]=A[3584:]@P
    codes[4]=A@U[:8].T;codes[4,3072:3584]=B[3072:3584]@V[:8].T
    truth=np.concatenate([A[3072:3584]@P,(A[3072:3584]@U[:8].T)[None]])
    translation=np.square(codes[:,3072:3584]-truth).mean((1,2))
    tasks=[];cost=[]
    for j,(t,r,delay) in enumerate([(64,.6,4),(512,.94,16)]):
        u=z[t:,4*j:4*j+4].astype(float)
        y=((u@qs[j][0])*trace(u,r)).sum(1)/2
        assert y.var()>.1
        a=rng.choice([-1,1],3072-t);obs=a*y[:len(a)]+rng.normal(0,.15,len(a))
        fits=[read(x[t:],r,obs*a,delay) for x in codes]
        pred=np.column_stack([s[0] for s in fits]+[np.zeros(len(y))])
        loss=np.stack([(pred-y[:,None])**2,abs(y[:,None])-y[:,None]*np.where(pred>=0,1,-1)],1)
        samples=[]
        for l,h in spans:
            cost.extend(loss[l-t:h-t].mean(0))
            for b in (l,l+loss[l-t:h-t,0,0].argmax()):
                samples.append(dict(t=b,input=(R if 3072<=b<3584 else A)[b],current=codes[:,b],past=[v[b-t] for _,v in fits],pred=pred[b-t],target=y[b-t]))
        tasks.append(dict(pred=pred,target=y,samples=samples))
    c=np.array(cost);h=3300
    W=fit(R[2560:3072],A[2560:3072]);W0=fit(R[:64],A[:64])
    return dict(seed=k,d=d,cost=c,tasks=tasks,overlap=over,translation=translation,view=dict(B=R[h],A=A[h],new=R[h]@W,old=R[h]@W0),win=[c[i,0]<c[i,1] for i in (6,16)])

def estimate(rows):
    draws=np.random.default_rng([580,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,1,2,4]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    rows=[run(k,d) for d in (16,64) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

