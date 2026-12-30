from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r534.fields import network,bound
sys.path.insert(0,str(here.parent/'525'))
from source import load
images,_=load()
def world(k):
    r=np.random.default_rng([534,k]);frames=[]
    for j in range(6):
        n=(1,4,12)[j//2]
        for a in range(8):
            if (k+j)%2==0:
                y=np.zeros((24,28,28))
                for i in r.choice(112,n,replace=False):
                    b=np.pad(images[k,i]/255,((0,14),(0,14)))
                    pos=r.integers(28,size=2)
                    speed=r.choice([(u,v) for u in (-1,0,1) for v in (-1,0,1) if u or v])
                    for t in range(24):y[t]=np.maximum(y[t],np.roll(b,pos+t*speed,(0,1)))
                frames.extend(.25+.5*y)
            else:
                y=np.zeros((28,28));old=y
                ids=r.choice(784,n,replace=False)
                phase=r.uniform(0,2*np.pi,n);w=r.uniform(.2,1.2,n)
                for t in range(24):
                    lap=sum(np.roll(y,s,axis) for s in (-1,1) for axis in (0,1))-4*y
                    y,old=y+.96*(y-old)+.18*lap,y
                    y.flat[ids]+=.4*np.sin(phase+t*w)
                    frames.append(.5+.25*np.tanh(y))
    return np.array(frames)
def split(k):
    a=np.arange(240).reshape(6,40)
    d,w=a[k%2::2],a[1-k%2::2]
    return [*d,*w,d[1:].ravel(),w[1:].ravel(),d[1:,:5].ravel(),w[1:,:5].ravel()]
def run(k):
    y=world(k);p,paths=network(y,k)
    idx=np.arange(288).reshape(48,6)[:,:5].ravel()
    loss=((p[idx]-y[4*idx+4,None])**2).mean((2,3))
    floor=bound(y[4::4],paths)[idx]
    g=split(k);cost=np.array([loss[i].mean(0) for i in g]);samples=[]
    for j in [a[2] for a in g[:6]]+[80+np.argmax(loss[80:,0]-loss[80:,4])]:
        i=idx[j];t=4*i+3
        samples.append(dict(t=int(t),x=y[[t-3,t-1,t,t+1]],out=p[i],cost=loss[j],axes=[a[2][i] for a in paths],input=[a[0][i] for a in paths],sent=[a[1][i] for a in paths]))
    return dict(seed=k,cost=cost,values=loss,floor=[floor[i].mean() for i in g],samples=samples,win=cost[6:8,0]<cost[6:8,1])
def estimate(rows):
    idx=np.random.default_rng([534,2]).integers(0,12,(50000,12))
    def stat(v):
        lo,hi=np.quantile(v[idx].mean(1),[.025,.975])
        return [v.mean(),lo,hi,int(sum(v>0)),v.min(),int(v.argmin())]
    c=np.array([r['cost'] for r in rows])
    return dict(cost=c.mean(0),floor=np.mean([r["floor"] for r in rows],0),effects=[[stat(100*(1-x[:,0]/v)) for v in x.T] for x in c.transpose(1,0,2)])
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))



