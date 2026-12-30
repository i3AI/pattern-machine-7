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
def trial(k,net,params):
    r=np.random.default_rng([732,k]);states=np.tile(r.normal(size=(256,6)),(8,1,1))
    scores=[];cases=[];worst=-1;actions=[]
    for t in range(16):
        x=r.normal(size=(256,8,12));g=r.normal(size=(256,6));g/=np.linalg.norm(g,axis=1,keepdims=True)
        motor=outcome(x,0,params)[0]
        p,mid=net.issue(x,states,motor)
        pick=(p*g[:,None,None]).sum(3).argmax(2)
        inp=np.concatenate([np.broadcast_to(states.transpose(1,0,2)[:,:,None],p.shape),np.broadcast_to(motor[:,None],p.shape)],-1)
        y=outcome(inp,1,params)[1]
        val=(y*g[:,None,None]).sum(3)
        reg=val.max(2)-np.take_along_axis(val,pick[:,:,None],2)[:,:,0]
        err=((p-y)**2).mean((2,3))
        scores.append([reg,err]);actions.append(pick)
        def ex(j):return dict(t=t,j=int(j),x=x[j],g=g[j],p=p[j],y=y[j],pick=pick[j],loss=reg[j],state=states[:,j],motor=motor[j],mid=mid[j])
        if not t:cases.append(ex(0))
        j=reg[:,0].argmax()
        if reg[j,0]>worst:bad=ex(j);worst=reg[j,0]
        states=y[np.arange(256)[:,None],np.arange(8),pick].transpose(1,0,2)
    return np.array(scores),cases+[bad],np.stack(actions)
def run(k):
    net,params,log=train(k)
    s,data,acts=trial(k,net,params)
    np.save(here/f'train{k}.npy',log);np.save(here/f'acts{k}.npy',acts)
    cost=np.vstack([s.mean((0,2)),s[0].mean(1)])
    return dict(k=k,data=data,roles=net.roles,cost=cost,win=cost[:,0]<cost[:,1]),s
def stats(a):
    idx=np.random.default_rng([732,1]).integers(0,12,(50000,12))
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
