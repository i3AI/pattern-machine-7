import numpy as np,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r731.unit import System
def world(k):
    r=np.random.default_rng([731,k])
    def orth(n,d):return np.linalg.qr(r.normal(size=(n,d)))[0]
    a,m,b=orth(12,4),orth(6,4).T,orth(6,3)
    w=[np.vstack([r.normal(size=(12,8))/np.sqrt(12),np.zeros(8)]) for _ in range(6)]
    h=[np.vstack([r.normal(size=(8,6))/np.sqrt(8),np.zeros(6)]) for _ in range(6)]
    q=np.random.default_rng([731,k,1])
    return r,(a,m,b),w,h,q.normal(size=(2,512,12))
def outcome(x,i,params):
    a,m,b=params
    if not i:
        y=(abs(x@a)-np.sqrt(2/np.pi))/np.sqrt(1-2/np.pi)@m
        return y,y
    p=x[...,:3];v=x[...,3:6]
    for t in range(4):
        v=.84*v-.18*p
        if t==0:v=v+.5*np.tanh(x[...,6:]@b)
        p=p+v
        if t==0:y=np.concatenate([p,v],-1)
    return y,np.concatenate([p,v],-1)
def draw(r):
    x=r.normal(size=(8,256,4,12));g=r.normal(size=(8,256,6))
    return x,g/np.linalg.norm(g,axis=2,keepdims=True),.10*r.normal(size=(2,8,256,6)),r.random((2,8,16,16)).argsort(3)
from pm7.integrated.r732.unit import Chain
def train(k):
    r,params,w,h,_=world(k)
    net=Chain(w,h);states=np.zeros((256,6));q=np.arange(256);log=[]
    for visit,n in enumerate([256,256,64,64]):
        i=visit%2
        for t in range(0,n,8):
            offers,g,noise,perm=draw(r)
            trace=[]
            for f in range(8):
                x=offers[f].copy()
                if i:x[:,:,:6]=states[:,None]
                p=net.base.issue(x,i);pick=(p*g[f,:,None]).sum(2).argmax(1)
                y,z=outcome(x,i,params)
                if i:states=z[q,pick]
                trace.append((x[q,pick],p[q,pick],y[q,pick],z[q,pick]))
                log.append(pick)
            X,P,Y,Z=[np.stack(a).reshape(8,16,16,-1) for a in zip(*trace)]
            def teach(arr,j):return np.take_along_axis(arr+noise[j].reshape(8,16,16,6),perm[j,...,None],axis=2)
            net.learn(i,X,P,teach(Y,0),teach(Z,1))
    return net,params,np.array(log,dtype=np.uint8)
from pm7.integrated.r733.unit import Wiring
def setup(k,params):
    r=np.random.default_rng([733,k]);rot=np.linalg.qr(r.normal(size=(6,6)))[0]
    x=r.normal(size=(256,12));s=r.normal(size=(256,6))
    y=outcome(np.column_stack([s,outcome(x,0,params)[0]@rot]),1,params)[1]
    q=np.random.default_rng([733,k,1])
    xx=q.normal(size=(1024,8,12));ss=q.normal(size=(1024,1,6));g=q.normal(size=(1024,6))
    return rot,x,s,y+.1*r.normal(size=y.shape),xx,np.broadcast_to(ss,(1024,8,6)),g/np.linalg.norm(g,axis=1,keepdims=True)
def run(k):
    net,params,log=train(k)
    rot,x,s,y,xx,ss,g=setup(k,params)
    model=Wiring(net)
    motor=outcome(xx,0,params)[0]@rot
    truth=outcome(np.concatenate([ss,motor],-1),1,params)[1]
    val=(truth*g[:,None]).sum(2);scores=[];data=[]
    for t in range(256):
        model.learn(x[t],s[t],y[t])
        if t not in (15,255):continue
        p,mid,cmd=model.issue(xx,ss,rot)
        pick=(p*g[:,None,None]).sum(3).argmax(2)
        reg=val.max(1)[:,None]-np.take_along_axis(val,pick,1)
        scores.extend([reg,((p-truth[:,None])**2).mean((2,3))])
        def ex(j):return dict(t=int(j),x=xx[j],state=ss[j,0],g=g[j],p=p[j],y=truth[j],pick=pick[j],loss=reg[j],mid=mid[j],cmd=cmd[j],motor=motor[j])
        data.append([ex(0),ex(reg[:,0].argmax())])
    scores=np.stack(scores);cost=scores.mean(1)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),scores
def stats(a):
    idx=np.random.default_rng([733,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
