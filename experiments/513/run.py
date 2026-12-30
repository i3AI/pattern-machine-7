from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r513.levels import levels
from pm7.integrated.r492.local import solve
N=32768
sizes=[256,2048,16384]
def world(k):
    r=np.random.default_rng([513,k])
    z=r.normal(size=(N+8,26))
    coef=np.repeat([.97,.95,.98,.97],[2,4,16,4])
    z[1:]*=np.sqrt(1-coef**2)
    for i in range(1,len(z)):z[i]+=coef*z[i-1]
    shared=z[:,:2].copy()
    def orth(n):
        q,a=np.linalg.qr(r.normal(size=(n,n)))
        return q*np.sign(a.diagonal())
    mats=np.stack([[orth(8) for _ in range(4)] for j in range(2)])
    inputs=[]
    for i in range(4):
        j=2+2*(i//2)
        v=np.column_stack([shared[:N],1.3*z[:N,j:j+2],1.3*z[:N,6+i*4:10+i*4]])
        x=v@mats[0,i].T

        inputs.append(x+.2*r.normal(size=x.shape))
    y=np.column_stack([z[8:,i:i+2]@orth(2).T+.2*r.normal(size=(N,2)) for i in (0,2,6)])
    return inputs,y

def heads(msg,y,start):
    cols=np.concatenate([np.ones((N,5,1)),msg],2)
    cut=slice(start,24576)
    w=np.stack([solve(a[cut],y[cut]) for a in cols.transpose(1,0,2)])
    return np.einsum('tki,kji->tkj',cols,w)
def pair(a,b,f,h,i):
    s=np.searchsorted(b[0],i+h)
    s=min(s,len(b[0])-1)
    u=np.searchsorted(a[0],b[0][s]-h,side='right')-1
    return dict(t=int(a[0][u]),target_t=int(b[0][s]),x=a[1][u],out=f[1][u],y=b[1][s])
def run(k):
    x,y=world(k)
    m,t,pairs,_=levels(x)
    p=np.stack([heads(m,y,24576-size) for size in sizes],1)
    loss=((p-y[:,None,None])**2).reshape(N,3,5,3,2).mean(4)
    cost=loss[24584:].mean(0)
    worst=24584+int((loss[24584:,2,0,0]-loss[24584:,2,3,0]).argmax())
    examples=[dict(t=i,msg=m[i],out=p[i],target=y[i],pairs=[pair(*a,i) for a in pairs]) for i in [25000,30000,worst]]
    return dict(seed=k,cost=cost,examples=examples,sent=t,win=[bool(v[0,0]<v[3,0]) for v in cost])
def estimate(rows):
    idx=np.random.default_rng([513,2]).integers(0,24,(50000,24))
    def stat(d):
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        return [d.mean(),lo,hi,int((d>0).sum()),d.min(),int(d.argmin())]
    c=np.array([r['cost'] for r in rows])
    return dict(cost=c.mean(0),effects=[[[[stat(100*(1-a[:,i,j]/a[:,b,j])) for b in range(5)] for i in range(5)] for j in range(3)] for a in c.transpose(1,0,2,3)])
if __name__=='__main__':
    rows=[run(k) for k in range(24)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
