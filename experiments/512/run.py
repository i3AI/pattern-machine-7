from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r512.reference import paths
from pm7.integrated.r492.local import solve
N=12288
windows=[(4360,6144),(6144,6656),(8192,9216),(9216,9728),(11264,N)]
def world(k,stable):
    r=np.random.default_rng([512,k])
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
        if i not in stable:x[6144:9216]=v[6144:9216]@mats[1,i].T
        inputs.append(x+.2*r.normal(size=x.shape))
    y=shared[8:]@orth(2).T+.2*r.normal(size=(N,2))
    return inputs,y

def heads(msg,y,start):
    cols=np.concatenate([np.ones((N,6,1)),msg],2)
    cut=slice(start,start+256)
    w=np.stack([solve(a[cut],y[cut]) for a in cols.transpose(1,0,2)])
    return w,np.einsum('tki,kji->tkj',cols,w)
def pair(a,b,f,h,i):
    s=np.searchsorted(b[0],i+h)
    s=min(s,len(b[0])-1)
    u=np.searchsorted(a[0],b[0][s]-h,side='right')-1
    return dict(t=int(a[0][u]),target_t=int(b[0][s]),x=a[1][u],out=f[1][u],y=b[1][s])
def run(k):
    conditions=[]
    for stable in [(3,),(0,),(),range(4)]:
        x,y=world(k,stable)
        msg,t,pairs,_=paths(x)
        w,p=heads(msg,y,4096)
        if not conditions:first=msg[:6144].copy();weights=w
        np.testing.assert_array_equal(first,msg[:6144])
        np.testing.assert_array_equal(w,weights)
        np.testing.assert_array_equal(first[:,:2],first[:,2:4])
        loss=((p-y[:,None])**2).mean(2)
        cost=[loss[a:b].mean(0) for a,b in windows]
        samples=[]
        for i in [5000,6600,8800,11000,int(8192+(loss[8192:9216,0]-loss[8192:9216,5]).argmax())]:
            samples.append(dict(t=i,msg=msg[i],out=p[i],target=y[i],examples=[pair(*a,i) for a in pairs]))
        conditions.append(dict(cost=cost,samples=samples,sent=t))
    return dict(seed=k,conditions=conditions,win=bool(conditions[0]['cost'][2][0]<conditions[1]['cost'][2][0]))
def estimate(rows):
    idx=np.random.default_rng([512,2]).integers(0,24,(50000,24))
    def stat(d):
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        return [d.mean(),lo,hi,int((d>0).sum()),d.min(),int(d.argmin())]
    c=np.array([[a['cost'] for a in r['conditions']] for r in rows])
    def summary(v):
        return [[[stat(d) for d in phase.T] for phase in arm.transpose(1,0,2)] for arm in v.transpose(1,0,2,3)]
    return dict(cost=c.mean(0),effects=summary(100*(1-c[:,0:1,:,0:1]/c)),skill=summary(100*(1-c/c[:,:,:,5:])))
if __name__=='__main__':
    rows=[run(k) for k in range(24)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
