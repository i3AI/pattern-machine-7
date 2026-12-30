from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r501.state import observe,predict
names=['Support','Last','Forecast','Pool','Product','Sketch','Clock','Constant','Identity']
def world(k):
    r=np.random.default_rng([501,k])
    mats=[]
    for _ in range(4):
        q,a=np.linalg.qr(r.normal(size=(8,8)));mats.append(q*np.sign(a.diagonal()))
    lengths=r.integers(64,129,264)
    perm=np.r_[np.arange(8),r.permutation(np.arange(8,264))]
    noise=r.normal(size=(lengths.sum()+1,8))
    for ids in [np.arange(264),perm]:
        rule=np.repeat(ids%4,lengths[ids])
        x=noise.copy()
        for t,l in enumerate(rule):x[t+1]=.82*(mats[l]@x[t])+np.sqrt(1-.82**2)*noise[t+1]
        yield x,rule

def inputs(k,x,rule):
    times=np.arange(544,len(x)-160,16)
    w,p,bank=observe(x,times)
    window=x[times[:,None]+np.arange(-32,1)]
    cross=window[:,:-1].transpose(0,2,1)@window[:,1:]/32
    basis=np.linalg.qr(np.random.default_rng([501,k,1]).normal(size=(64,8)))[0]
    a=2*np.pi*times[:,None]/np.array([96,192,384,768])
    msg=np.stack([8*w,x[times],np.einsum('tk,tki->ti',w,p),window[:,1:].mean(1),
                  cross.diagonal(axis1=1,axis2=2),cross.reshape(len(times),64)@basis,
                  np.c_[np.sin(a),np.cos(a)],np.zeros_like(w),np.eye(8)[rule[times-1]]],1)
    y=x[times[:,None]+np.arange(128,161)]
    return times,msg,(y[:,:32]*y[:,1:]).mean(1),p,bank

def run(k):
    r=dict(seed=k,blocks=[])
    for x,rule in world(k):
        t,m,y,p,bank=inputs(k,x,rule)
        out=predict(m,y)
        loss=((out-y[:,None])**2).mean(2)
        early=(t>=4096)&(t<8192);late=t>=8192
        samples=[]
        for i in [*np.flatnonzero(late)[:2],len(t)-1,int(np.where(late,loss[:,0]-loss[:,4],-np.inf).argmax())]:
            j=t[i]
            samples.append(dict(t=int(j),x=x[j],next=x[j+1],lower=p[i],msg=m[i],target=y[i],out=out[i],err=loss[i]))
        r['blocks'].append(dict(cost=[loss[early].mean(0),loss[late].mean(0)],samples=samples,
                                n=[int(early.sum()),int(late.sum())],bank=bank))
    c=r['blocks'][0]['cost'][1]
    r.update(product=bool(c[0]<c[4]),sketch=bool(c[0]<c[5]))
    return r

def estimate(rows):
    c=np.array([[b['cost'] for b in r['blocks']] for r in rows])
    gain=100*(1-c[:,:,:,:1]/c)
    idx=np.random.default_rng([501,2]).integers(0,24,(50000,24))
    def stat(d):
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        return [d.mean(),lo,hi,int((d>0).sum()),d.min(),int(d.argmin())]
    effects=[]
    for a in [gain[:,:,0],gain[:,:,1],gain[:,:,1]-gain[:,:,0]]:
        effects.append([[stat(d) for d in b.T] for b in (a[:,0],a[:,1],a[:,0]-a[:,1])])
    return dict(cost=c.mean(0),effects=effects)

if __name__=='__main__':
    rows=[run(k) for k in range(24)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
