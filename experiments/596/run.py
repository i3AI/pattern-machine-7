from pathlib import Path
import sys,json,importlib,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r596.wire import wire,pairs
motor=importlib.import_module('experiments.590.run')
platform=importlib.import_module('experiments.591.run')
old=[json.loads((here.parent/str(i)/'results.json').read_text()) for i in (590,591)]
windows=[(2048,4096),(4096,5120),(16384,20480),(20480,20992),(22528,24576)]
def world(k):
    rng=np.random.default_rng([596,k]);perm=rng.permutation(4)
    known=[pairs.index(tuple(np.where(perm//2==j)[0])) for j in (0,1)]
    P=np.stack([np.linalg.qr(rng.normal(size=(12,8)))[0] for j in range(4)])
    Q=np.stack([[np.linalg.qr(rng.normal(size=(12,8)))[0] for _ in (0,1)] for j in range(3)])
    it=motor.stream(k);_,(x,b,y),e,f,_,_=next(it)
    xs=[x];bs=[b];ys=[y[:,:2]]
    choices=np.array([int(c,16) for c in old[0][k]['choices'][0]])
    for j in range(30):
        (x,b,y),_=next(it);a=np.arange(512)*16+choices[j*512:j*512+512]
        xs.append(x[a]);bs.append(b[a]);ys.append(y[a,:2])
    X=np.vstack(xs);B=np.vstack(bs)+e[:16384];T=np.vstack(ys)
    R,L,U,g,h,_=platform.world(k)
    S=np.array(old[1][k]['trajectory']);a=np.r_[np.zeros(1024,int),np.array(old[1][k]['choices'])[:,0]]
    u=U[np.arange(8192),a];w=S[:,:4].reshape(-1,2,2);v=S[:,4:]
    z=np.tanh(.73*np.einsum('bij,nbj->nbi',R,w)+.65*np.einsum('bij,nbj->nbi',L,u)+.12*v[:,None])
    truth=np.tanh(.7*np.tanh(.7*v+.45*w.sum(1))+.45*z.sum(1))
    inputs=np.zeros((8192,2,2,12));inputs[:,:,:,0]=1;inputs[:,:,0,1:3]=w;inputs[:,:,0,3:5]=v[:,None];inputs[:,:,0,5:]=h;inputs[:,:,1,1:3]=u
    Z=np.zeros((8192,2,12));Z[:,:,:2]=z;Z[:,:,2:4]=w;Z[:,:,4:6]=v[:,None];Z[:,:,6]=1
    def join(p,m):return np.concatenate([p[:4096],m,p[4096:]])
    x=join(inputs.reshape(-1,4,12),X)[:,perm]
    target=join(truth,T)
    dom=join(np.zeros(8192,int),np.ones(16384,int))
    def clock(value,d):
        a=np.full_like(value,np.nan)
        for l,r in [(0,4096),(4096,20480),(20480,24576)]:
            j=d[dom[l]];a[l+j:r]=value[l:r-j]
        return a
    V=rng.normal(size=(24576,8,2));V/=np.linalg.norm(V,axis=2,keepdims=True)
    return x,clock(join(Z,B),(1,6)),clock(join(truth,T+f[:16384,:2]),(2,18)),Q,P,dom,known,target,V
def run(k):
    *args,target,V=world(k);pred=[];routes=[];samples={}
    for t,out,info in wire(*args):
        pred.append(out)
        if info is None:routes.append(None);continue
        routes.append({l:a for l,a in info.items() if l not in ['messages','fixed','special','previous']})
        for j,(l,b) in enumerate(windows):
            if l<=t<b:
                errors=((out[:,0]-target[t:t+512])**2).mean(1)
                for m,i in enumerate([0,errors.argmax()]):
                    if (j,m) not in samples or m and errors[i]>samples[j,m]['err']:
                        samples[j,m]=dict(t=t+i,err=errors[i],x=args[0][t+i],out=out[i],target=target[t+i],v=V[t+i],messages=info['messages'][i],fixed=info['fixed'][i],special=info['special'][i],previous=info['messages'][i-1] if i else info['previous'])
    p=np.vstack(pred);ids=(p@V.transpose(0,2,1)).argmax(2)
    actual=np.einsum('bni,bi->bn',V,target)
    regret=actual.max(1)[:,None]-actual[np.arange(len(p))[:,None],ids]
    loss=np.stack([np.mean((p-target[:,None])**2,2),regret],1)
    cost=np.vstack([loss[a:b].mean(0) for a,b in windows])
    return dict(seed=k,cost=cost,loss=loss.reshape(48,512,2,8).mean(1),routes=routes,samples=[samples[i,j] for i in range(5) for j in (0,1)],win=[cost[5,0]<cost[5,j] for j in [1,3,6]])
def estimate(rows):
    draws=np.random.default_rng([596,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,5,3]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

