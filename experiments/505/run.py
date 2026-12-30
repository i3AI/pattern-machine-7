from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r504.message import Replace,norm
from pm7.integrated.r505.questions import test
def world(k):
    r=np.random.default_rng([505,k]);mats=[]
    for _ in range(4):
        q,a=np.linalg.qr(r.normal(size=(8,8)));mats.append(q*np.sign(a.diagonal()))
    lengths=r.integers(64,129,4096)
    g=np.random.default_rng([505,k,1])
    times=np.r_[768,768+np.cumsum(g.integers(192,321,863)+128)]
    rule=np.repeat(np.arange(4096)%4,lengths)
    x=r.normal(size=(int(times[-1])+145,8))
    assert len(rule)>=len(x)-1
    A=[.82*m for m in mats]
    x[1:]*=np.sqrt(1-.82**2)
    for t,h in enumerate(rule[:len(x)-1]):x[t+1]+=A[h]@x[t]
    Q,b=np.linalg.qr(np.random.default_rng([505,k,2]).normal(size=(64,8)))
    return x,times,Q*np.sign(b.diagonal())

def stream(k):
    x,times,Q=world(k);start=512;m=Replace(x)
    rows=[];after=[];fast=[]
    for t in times:
        m.update(x[start:t+1]);start=t+128
        w=norm(m.err)
        z=w@m.W.reshape(8,64)
        raw=x[t-32:t].T@x[t-31:t+1]/32
        mat=x[start:start+16].T@x[start+1:start+17]/16
        rows.append(np.stack([4*z,4*raw.ravel(),mat.ravel()]))
        after.append(x[start:start+2])
        if len(rows)>768:fast.append((x[start]@m.W,w))
    return np.stack(rows),np.stack(after),fast,times,Q

def run(k):
    rows,after,fast,times,Q=stream(k)
    x,y=after[768:].transpose(1,0,2)
    r=dict(seed=k,blocks=[])
    for n in [48,768]:
        out,msg,mat=test(*rows.transpose(1,0,2),Q,x,n)
        cost=((out-y)**2).mean(2)
        samples=[]
        for i in [0,95,int((cost[0]-cost[3]).argmax())]:
            samples.append(dict(i=i,t=int(times[768+i]),x=x[i],y=y[i],fast=fast[i][0],w=fast[i][1],inputs=[v[i] for v in msg],
                target=rows[768+i,2].reshape(8,8),mat=mat[:,i],out=out[:,i],err=cost[:,i]))
        r['blocks'].append(dict(cost=cost.mean(1),samples=samples))
    b=r['blocks'][1]['cost']
    r.update(full=bool(b[3]<b[2]),learn=bool(b[0]<b[1]))
    return r,rows,after

def estimate(rows):
    idx=np.random.default_rng([505,3]).integers(0,24,(50000,24))
    def stat(d):
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        return [d.mean(),lo,hi,int((d>0).sum()),d.min(),int(d.argmin())]
    c=np.array([[b['cost'] for b in r['blocks']] for r in rows])
    a=100*(1-c[:,:,:,None]/c[:,:,None,:])
    return dict(cost=c.mean(0),effects=[[[stat(d) for d in h.T] for h in v.transpose(1,0,2)] for v in (a[:,0],a[:,1],a[:,1]-a[:,0])])
if __name__=='__main__':
    rows=[];traces=[]
    for k in range(24):
        r,v,x=run(k);rows.append(r);traces.append(np.concatenate([v.reshape(864,-1),x.reshape(864,-1)],1))
        if k%6==5:print(k,flush=True)
    np.save(here/'traces.npy',np.array(traces))
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
