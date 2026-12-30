from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r511.unit import layers,paths
from pm7.integrated.r492.local import solve
N=12288
windows=[(4360,6144),(6144,9216),(9216,N),(8456,9208),(11528,12280)]
def world(k):
    r=np.random.default_rng([511,k])
    z=r.normal(size=(N+8,26))
    coef=np.repeat([.97,.95,.98,.97],[2,4,16,4])
    z[1:]*=np.sqrt(1-coef**2)
    for i in range(1,len(z)):z[i]+=coef*z[i-1]
    shared=z[:,:2].copy();shared[6144:9216]=z[6144:9216,22:24]
    def orth(n):
        q,a=np.linalg.qr(r.normal(size=(n,n)))
        return q*np.sign(a.diagonal())
    mats=np.stack([[orth(8) for _ in range(4)] for j in range(2)])
    inputs=[]
    for i in range(4):
        j=2+2*(i//2)
        v=np.column_stack([shared[:N],1.3*z[:N,j:j+2],1.3*z[:N,6+i*4:10+i*4]])
        x=v@mats[0,i].T
        x[6144:9216]=v[6144:9216]@mats[1,i].T
        inputs.append(x+.2*r.normal(size=x.shape))
    y=shared[8:]@orth(2).T+.2*r.normal(size=(N,2))
    return inputs,y

def heads(msg,y,start):
    cols=np.concatenate([np.ones((N,8,1)),msg],2)
    cut=slice(start,start+256)
    w=np.stack([solve(a[cut],y[cut]) for a in cols.transpose(1,0,2)])
    return np.einsum('tki,kji->tkj',cols,w)
def pair(a,b,f,h,i):
    s=np.searchsorted(b[0],i+h)
    s=min(s,len(b[0])-1)
    u=np.searchsorted(a[0],b[0][s]-h,side='right')-1
    return dict(t=int(a[0][u]),target_t=int(b[0][s]),x=a[1][u],out=f[1][u],y=b[1][s])
def run(k,net,other,y):
    msg,extra=paths(net,other)
    p=heads(msg,y,4096)
    loss=((p-y[:,None])**2).mean(2)
    cost=[loss[a:b].mean(0) for a,b in windows]
    fresh=[]
    for (a,b),start in zip(windows[3:],[8192,11264]):
        pred=heads(msg,y,start)[a:b]
        fresh.append(((pred-y[a:b,None])**2).mean((0,2)))
    samples=[]
    src,lo,mid,hi,end=net
    self1,self2,broken1,broken2,flat1,flat2=extra
    def align(stream):
        return mid[0][0],stream[1][np.searchsorted(stream[0],mid[0][0])]
    for t in [5000,7000,10000,int(9216+(loss[9216:,0]-loss[9216:,1]).argmax())]:
        e=[pair(*args,t) for args in [(src[0],src[1],lo[0],2),(mid[0],mid[2],hi[0],8),
            (src[0],src[0],self1,2),(align(self1),align(self1),self2,8),
            (src[0],other[0][1],broken1,2),(align(broken1),other[2][2],broken2,8),
            (src[0],src[2],flat1,8),(src[0],src[3],flat2,8)]]
        samples.append(dict(t=t,msg=msg[t],out=p[t],target=y[t],err=loss[t],examples=e))
    a=np.mean([cost[0],cost[2]],0)
    return dict(seed=k,cost=cost,fresh=fresh,samples=samples,sent=end[0][0],win=bool(a[0]<a[1]),flat=bool(a[0]<a[5]))
def estimate(rows):
    idx=np.random.default_rng([511,2]).integers(0,24,(50000,24))
    def stat(d):
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        return [d.mean(),lo,hi,int((d>0).sum()),d.min(),int(d.argmin())]
    c=np.array([r['cost'] for r in rows])
    fresh=np.array([r['fresh'] for r in rows])
    c=np.concatenate([c,c[:,[0,2]].mean(1,keepdims=True)],1)
    return dict(cost=c.mean(0),fresh=fresh.mean(0),effects=[[stat(d) for d in (100*(1-a[:,:1]/a)).T] for a in c.transpose(1,0,2)],
                excess=[stat(v) for v in (100*(c[:,3:5,0]/fresh[:,:,0]-1)).T])
if __name__=='__main__':
    data=[world(k) for k in range(24)]
    nets=[layers(x) for x,y in data]
    rows=[run(k,nets[k],nets[(k+1)%24],y) for k,(x,y) in enumerate(data)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
