from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r516.trust import apply
n=1536
windows=[(0,n),(n,n+128),(n,2*n),(2*n,2*n+1),(2*n,2*n+128),(2*n,3*n)]
def world(k):
    r=np.random.default_rng([516,k])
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
def stream(k,o):
    a,b=world(k)[::1-2*o]
    return np.vstack([a[:n],b[:n],a[n:]])
def run(k,o):
    y=stream(k,o)
    p,w,extra=apply(y,n)
    loss=((p-y[:,None])**2).mean(2)
    cost=np.stack([loss[a:b].mean(0) for a,b in windows])
    ex=[]
    for i in [80,n+8,2*n,2*n+16,2*n+int((loss[2*n:,0]-loss[2*n:,2]).argmax())]:
        j=i//8*8
        ex.append(dict(t=i,prev=y[i-1],block=y[j-8:j].mean(0),mean=y[j:j+8].mean(0),target=y[i],out=p[i],w=w[i],extra=[a[i] for a in extra]))
    return dict(seed=k,order=o,cost=cost,examples=ex,win=bool(cost[1,0]<cost[1,1]))
def estimate(rows):
    idx=np.random.default_rng([516,2]).integers(0,12,(50000,12))
    def stat(d):
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        return [d.mean(),lo,hi,int((d>0).sum()),d.min(),int(d.argmin())]
    c=np.array([r['cost'] for r in rows]).reshape(2,12,6,8)
    return dict(cost=c.mean(1),effects=[[[stat(v) for v in (100*(1-a[:,:1]/a)).T] for a in order.transpose(1,0,2)] for order in c])
if __name__=='__main__':
    rows=[run(k,o) for o in range(2) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
