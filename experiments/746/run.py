import numpy as np,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r727.unit import Unit
def feat(x,u):return (abs(x@u)-np.sqrt(2/np.pi))/np.sqrt(1-2/np.pi)
from pm7.integrated.r728.unit import Memory
from pm7.integrated.r729.unit import Recognizer
def world(k):
    r=np.random.default_rng([728,k]);b=np.linalg.qr(r.normal(size=(12,12)))[0]
    u=[b[:,:4],b[:,4:8],np.roll(b[:,4:8],1,axis=1)]
    m=np.linalg.qr(r.normal(size=(6,4)))[0].T
    w=[np.vstack([r.normal(size=(12,8))/np.sqrt(12),np.zeros(8)]) for _ in range(3)]
    h=[np.vstack([r.normal(size=(8,6))/np.sqrt(8),np.zeros(6)]) for _ in range(3)]
    lengths=np.r_[r.integers(224,272,3),r.integers(48,80,3)]
    lengths[-1]+=(-sum(lengths))%8
    visits=np.repeat(np.arange(6),lengths);ids=np.array([0,1,2,1,0,2])[visits]
    q=np.random.default_rng([728,k,1]);x=q.normal(size=(len(ids),8,12));g=q.normal(size=(len(ids),6))
    return r,u,m,w,h,visits,ids,x,g/np.linalg.norm(g,axis=1,keepdims=True)
from pm7.integrated.r730.unit import Agent,forecast
def offers(r):
    a=r.normal(size=(8,256,4,12));g=r.normal(size=(8,256,6));g/=np.linalg.norm(g,axis=-1,keepdims=True)
    return a,g,.15*r.normal(size=(8,256,6)),r.random((8,16,16)).argsort(2),r.integers(4,size=(8,256))
from pm7.integrated.r734.unit import Reader,codes
def practice(k):
    _,u,m,w,h,v,ids,_,_=world(k)
    ag=Agent(w,h,0);r=np.random.default_rng([730,k]);slots=[];log=[]
    for t in range(0,len(v),8):
        x,g,noise,perm,_=offers(r)
        p=ag.predict(x);a=(p*g[:,:,None]).sum(-1).argmax(2)
        raw=x[np.arange(8)[:,None],np.arange(256),a]
        y=np.stack([feat(b,u[i])@m for b,i in zip(raw,ids[t:t+8])])+noise
        z=np.take_along_axis(y.reshape(8,16,16,6),perm[...,None],axis=2)
        slots.extend([ag.train(raw.reshape(8,16,16,12),z)]*8);log.append(a)
    return ag,u,m,[int(np.bincount(np.array(slots)[v==j]).argmax()) for j in range(2)],np.vstack(log)
from pm7.integrated.r746.unit import Bank,orth,update,readouts
def sensors(net,u,m,x):
    z=np.concatenate(codes(net,x)[0],-1).reshape(len(x),72)
    h=np.concatenate([feat(x,i) for i in u[:2]],-1).reshape(len(x),32)
    return z,h,feat(x[:,-1],u[0])@m
def world746(k):
    r=np.random.default_rng([746,k])
    frame=orth(r.normal(size=(32,4)))
    axes=r.normal(size=(2,2,12));axes/=np.linalg.norm(axes,axis=1,keepdims=True)
    L=np.column_stack([frame[:,:2]@axes[0],frame[:,2:]@axes[1]])
    return r,L
def tests(k):
    r=np.random.default_rng([746,k,1]);x=r.normal(size=(1024,4,12))
    menus=r.normal(size=(3,1024,8,24));menus[0,:,:,12:]=0;menus[1,:,:,:12]=0
    return x,menus/np.linalg.norm(menus,axis=3,keepdims=True)
def train(r,net,u,m,L,t):
    x=r.normal(size=(128,4,12));z,h,f=sensors(net,u,m,x)
    a=r.integers(12,size=128)+12*int(t>=48)
    y=(h*L.T[a]).sum(1)
    return z,a,f+.15*r.normal(size=f.shape),y+.15*r.normal(size=len(a))
def assess(k,net,u,m,L,bank,states):
    x,M=tests(k);z,h,f=sensors(net,u,m,x);y=h@L
    read=readouts(bank,states)
    p=np.stack([z@e@w+b for e,w,b in read],1)
    loss=[];cases=[]
    for mnu in M:
        true=np.einsum('nai,ni->na',mnu,y)
        val=np.einsum('nai,nbi->nba',mnu,p[:,:,6:])
        pick=val.argmax(2)
        regret=true.max(1)[:,None]-np.take_along_axis(true,pick,1)
        loss.append(regret)
        def ex(j):return dict(j=int(j),x=x[j],z=z[j],menu=mnu[j],true=true[j],pred=val[j],target=np.r_[f[j],y[j]],out=p[j],msg=[z[j]@e for e,w,b in read])
        cases.append([ex(0),ex(regret[:,0].argmax())])
    loss.extend([((p[:,:,6:]-y[:,None])**2).mean(2),((p[:,:,:6]-f[:,None])**2).mean(2)])
    return loss,cases,p
def run(k):
    net,u,m,_,log=practice(k)
    np.save(here/f'practice{k}.npy',log.astype(np.uint8))
    r,L=world746(k);bank=Bank();s=np.random.default_rng([746,k,3])
    states=[orth(np.random.default_rng([746,k,2]).normal(size=(72,6)))]*3
    scores=[];cases=[];pred=[];path=[states]
    for t in range(96):
        z,a,f,y=train(r,net,u,m,L,t);perm=s.permutation(len(z))
        states=[update(e,bank.fit(e),z,a,f,y,i,perm) for i,e in enumerate(states)]
        bank.learn(z,a,f,y);path.append(states)
        if t in (47,95):
            l,c,p=assess(k,net,u,m,L,bank,states)
            scores.extend(l);cases.extend(c);pred.append(p)
    np.save(here/f'states{k}.npy',np.stack(path));np.save(here/f'pred{k}.npy',np.stack(pred))
    scores=np.stack(scores);cost=scores.mean(1)
    return dict(k=k,data=cases,cost=cost,win=cost[:,0]<cost[:,1]),scores
def stats(a):
    idx=np.random.default_rng([746,1]).integers(0,12,(50000,12))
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
