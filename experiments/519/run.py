from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r519.questions import predict
n=2048

def world(k):
    r=np.random.default_rng([519,k])
    code=np.frombuffer((here.parent/'434/code.txt').read_bytes(),np.uint8).reshape(-1,8)[2*k*n:2*k*n+2*n]
    bits=2*np.unpackbits(code[:,:,None],axis=2).mean(1)-1
    state=np.zeros((4,2));motion=[]
    for i in range(2*n):
        if i%192==0:
            angle=r.uniform(.025,.6,4);c=np.cos(angle);s=np.sin(angle)
        a,b=state.T
        state=.97*np.column_stack([c*a-s*b,s*a+c])+r.normal(0,.15,(4,2))
        motion.append(state.flatten())
    return np.array(motion)@np.linalg.qr(r.normal(size=(8,8)))[0]+r.normal(0,.15,(2*n,8)),bits
def run(k,o):
    a,b=world(k)[::1-2*o]
    y=np.stack([a.reshape(4,1024,8),b.reshape(4,1024,8)],1).reshape(-1,8)
    p,w,z,f,B=predict(y)
    new=[predict(v) for v in np.split(y,8)]
    p=np.concatenate([p,np.vstack([r[0][:,0] for r in new])[:,None]],1)
    loss=((p-y[:,None])**2).mean(2)
    t=np.arange(len(y));age=t%1024;visit=t//2048
    masks=[(visit>0)&(age>=40),visit==0,(visit==1)&(age>=40)&(age<128),(visit>1)&(age>=40)&(age<128),t>=0]
    groups=[[m&((t//1024%2)==(d^o)) for m in masks] for d in [0,1]]
    cost=np.array([[loss[m].mean(0) for m in g] for g in groups])
    weight=np.array([[w[m].mean(0) for m in g] for g in groups])
    samples=[]
    for g in groups:
        for i in [int(np.flatnonzero(g[2])[0]),int(np.where(g[0],loss[:,0]-loss[:,1],-np.inf).argmax())]:
            j=i%1024;fresh=new[i//1024]
            samples.append(dict(t=i,x=y[i-1],target=y[i],out=p[i],w=w[i],features=z[i],fits=f[i],prior=B[i//8-4],history=y[i//8*8-32:i//8*8],reset=[v[j] for v in fresh[:4]],resetprior=fresh[4][j//8-4]))
    return dict(seed=k,order=o,cost=cost,weight=weight,samples=samples,win=[bool(a[0,0]<a[0,1]) for a in cost])
def estimate(rows):
    idx=np.random.default_rng([519,2]).integers(0,12,(50000,12))
    def stat(d):
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        return [d.mean(),lo,hi,int((d>0).sum()),d.min(),int(d.argmin())]
    c=np.array([r['cost'] for r in rows]).reshape(2,12,2,5,9).mean(0)
    return dict(cost=c.mean(0),weights=np.mean([r['weight'] for r in rows],0),effects=[[[stat(v) for v in (100*(1-a[:,:1]/a)).T] for a in b.transpose(1,0,2)] for b in c.transpose(1,0,2,3)])
if __name__=='__main__':
    rows=[run(k,o) for o in range(2) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

