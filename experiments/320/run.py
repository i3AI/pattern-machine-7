import numpy as np,sys,json,runpy
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.hierarchy_v1 import Hierarchy,neighbors,history,future
truth=runpy.run_path(str(here.parent/'319/run.py'))['truth']
def field(s):
    rng=np.random.default_rng(s)
    z=np.empty((9601,96));z[0]=rng.normal(0,.5,96)
    noise=rng.normal(0,.5*np.sqrt(1-.98**2),(9600,96))
    labels=[]
    for i in range(2400):
        if i%600==0 or rng.random()<.025:
            p=([0,1,2],[3,4,5],[0,1,2],range(6))[i//600]
            r=np.roll(np.repeat(rng.permutation(p),96//len(p)),rng.integers(96))
        else:r=np.roll(r,1-2*(s%2))
        labels.append(r)
        for t in range(i*4,i*4+4):
            z[t+1]=(neighbors(z[t])*truth[r]).sum(1)+noise[t]
    return z,np.stack(labels)
def run(s):
    z,l=field(s)
    net=Hierarchy()
    x=neighbors(z[:-1]);y=z[1:];h=history(x);v=history(y[:,:,None])
    losses=[];short=[];merges=[];examples=[];trace=[]
    if s==32000:
        alt=Hierarchy();other=z[:405].copy();other[401:]*=-1
        ox=neighbors(other[:-1]);oy=other[1:];oh=history(ox);ov=history(oy[:,:,None])
    for i,r in enumerate(l):
        t=4*i;sl=slice(t,t+4)
        f=net.forecast(z[t])
        if s==32000 and i<=100:
            assert np.allclose(f,alt.forecast(other[t]))
            of=alt.observe(ox[sl],oy[sl],oh[sl],ov[sl])[0]
            if i==100:assert np.allclose(h[t],oh[t])
        marked=future(z[t],truth[r])
        pred=np.vstack((f,marked[-1]))
        losses.append(((pred-y[t+3])**2).mean(1))
        if s==32000 and i<100:trace.append((net.flat_input,y[t+3]))
        if s==32000 and i==100:
            H,Y=[np.concatenate(q) for q in zip(*trace)]
            weights=np.linalg.lstsq(np.vstack((H,np.sqrt(.05)*np.eye(18))),np.r_[Y,np.zeros(18)],rcond=None)[0]
            assert np.allclose(f[4],(net.flat_input@weights).clip(-3,3))
        state=net.lower.bank.size
        g,m,w=net.observe(x[sl],y[sl],h[sl],v[sl])
        if s==32000 and i==100:assert np.allclose(of[:,0],g[:,0])
        if m:merges.append(i+1)
        short.append(((g-y[sl])**2).mean((1,2)))
        if i in (400,600,1000,1200,1600,1800,2200):
            examples.append(dict(block=i+1,x=z[t],past=z[t-4],target=z[t+4],pred=pred,rule=r,lower=g[0],blend=g[1],path=net.path,actual=y[sl],weight=w,slots=state))
    a=np.array(losses);b=np.array(short);ix=np.arange(len(a))%600>=400
    phase=a.reshape(4,600,6)[:,400:].mean(1)
    avg=a[ix].mean(0);near=b[ix].mean(0)
    after=[i for i in merges if i<len(a)]
    return dict(seed=s,examples=examples,phase=phase,avg=avg,near=near,merges=len(merges),after=a[after].mean(0) if after else None,offset=int(net.offset.argmin()-2),passes=bool((phase[:,0]<=.9*phase[:,2]).all() and (phase[:,0]<=.9*phase[:,4]).all() and avg[0]<=1.1*avg[3]+.002),stable=avg[0]<=.9*avg[1],feedback=near[1]<=.95*near[0])
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(s) for s in range(32000,32020)],default=lambda x:x.tolist(),allow_nan=False))
