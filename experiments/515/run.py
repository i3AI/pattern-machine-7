from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r515.age import network
from pm7.integrated.r492.local import solve
N=32768

def world(k):
    r=np.random.default_rng([515,k])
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
    cols=np.concatenate([np.ones((N,7,1)),msg],2)
    cut=slice(start,24576)
    w=np.stack([solve(a[cut],y[cut]) for a in cols.transpose(1,0,2)])
    return np.einsum('tki,kji->tkj',cols,w)
def mask(k,j):
    r=np.random.default_rng([515,k,j]);seen=np.ones(N,bool)
    for t in range(0,N,512):
        length=r.choice([16,48,96,128] if t<24576 else [32,80,160,224])
        start=t+r.integers(16,513-length)
        seen[start:start+length]=False
    return seen
def run(k):
    x,y=world(k)
    seen=mask(k,9)
    m,age,gates,lower=network(x,seen,mask(k,10))
    p=heads(m,y,8192)
    loss=((p-y[:,None])**2).reshape(N,7,3,2).mean(3)
    test=np.arange(N)>=24584
    cost=np.stack([loss[test&(seen==v)].mean(0) for v in [False,True]])
    worst=np.argmax(np.where(test&~seen,loss[:,0,0]-loss[:,4,0],-np.inf))
    examples=[]
    for i in [24585,int(np.flatnonzero(test&~seen)[0]),int(np.argmax(age[24584:])+24584),int(worst)]:
        j=i//16;t=j*16
        examples.append(dict(t=i,msg=m[i],out=p[i],target=y[i],clock=t,raw=np.concatenate([v[t] for v in x[1:]]),lower=lower[t//4],
                    lowTarget=x[0][t+2],available=bool(seen[t+2]),age=int(age[i]),gates=gates[i]))
    return dict(seed=k,silent=int((test&~seen).sum()),cost=cost,examples=examples,win=[bool(v<cost[0,4,0]) for v in cost[0,:,0]])
def estimate(rows):
    idx=np.random.default_rng([515,2]).integers(0,24,(50000,24))
    def stat(d):
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        return [d.mean(),lo,hi,int((d>0).sum()),d.min(),int(d.argmin())]
    c=np.array([r['cost'] for r in rows])
    return dict(cost=c.mean(0),effects=[[[[stat(100*(1-a[:,i,j]/a[:,b,j])) for b in range(7)] for i in range(7)] for j in range(3)] for a in c.transpose(1,0,2,3)])
if __name__=='__main__':
    rows=[run(k) for k in range(24)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))


