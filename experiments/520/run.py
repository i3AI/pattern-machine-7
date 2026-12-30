from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r520.intervention import test
n=2048

def world(k):
    r=np.random.default_rng([520,k])
    code=np.frombuffer((here.parent/'434/code.txt').read_bytes()[32768:],np.uint8).reshape(-1,8)[2*k*n:2*k*n+2*n]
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
    p,w,B,log,f,local,z=test(y)
    loss=((p-y[:,None])**2).mean(2)
    t=np.arange(len(y));age=t%1024
    cost=[];records=[];samples=[]
    for d in range(2):
        mask=(t>=2048)&(age>=40)&(t//1024%2==(d^o))
        cost.append([loss[m].mean(0) for m in [mask,mask&(age<128),mask&(age>=128)]])
        r=log[t[mask]//8-4]
        records.append([np.mean(r[:,0]!=r[:,1]),np.mean(r[:,2])])
        for i in [int(t[mask][0]),int(np.where(mask,loss[:,0]-loss[:,4],-np.inf).argmax())]:
            j=i//8*8
            samples.append(dict(t=i,x=y[i-1],target=y[i],out=p[i],w=w[i],prior=B[j//8-4],ids=log[j//8-4],fits=f[i],local=local[i],features=z[i],history=y[j-33:j]))
    return dict(seed=k,order=o,cost=cost,records=records,samples=samples,win=[bool(a[0][0]<a[0][4]) for a in cost])
def estimate(rows):
    idx=np.random.default_rng([520,2]).integers(0,12,(50000,12))
    def stat(d):
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        return [d.mean(),lo,hi,int((d>0).sum()),d.min(),int(d.argmin())]
    c=np.array([r['cost'] for r in rows]).reshape(2,12,2,3,6).mean(0)
    return dict(cost=c.mean(0),records=np.mean([r['records'] for r in rows],0),effects=[[[stat(v) for v in (100*(1-a[:,:1]/a)).T] for a in b.transpose(1,0,2)] for b in c.transpose(1,0,2,3)])
if __name__=='__main__':
    rows=[run(k,o) for o in range(2) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))


