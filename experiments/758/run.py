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
from pm7.integrated.r747.unit import Reader,maps,inputs,read
def start(k):
    net,u,m,_,log=practice(k)
    r,L=world746(k);bank=Bank()
    for t in range(96):bank.learn(*train(r,net,u,m,L,t))
    return net,u,m,log,L,bank
from pm7.integrated.r748.unit import init
from pm7.integrated.r751.unit import Unit
from pm7.integrated.r758.unit import Reader
def timeline(k,L):
    r=np.random.default_rng([758,k]);V=np.linalg.svd(L,full_matrices=True)[0][:,4:]
    bases=V@orth(r.normal(size=(28,8)))
    q=r.normal(size=(160,8));q/=np.linalg.norm(q,axis=1,keepdims=True)
    ang=r.uniform(.5,2.6,4)*r.choice([-1,1],4);c=np.cos(ang);s=np.sin(ang)
    for j in range(1,160):
        a,b=np.split(q[j-1],2);v=np.r_[c*a-s*b,s*a+c*b]+.35*q[j];q[j]=v/np.linalg.norm(v)
    D=q@bases.T
    lens=8*r.integers(8,25,160);seq=np.repeat(np.arange(160),lens)
    age=np.arange(len(seq))-np.r_[0,np.cumsum(lens)][seq]
    return seq,age,seq//60,seq%60,D
def stream(k):
    net,u,m,log,L,bank=start(k)
    mu,_,F,C=init(bank,k)
    seq,age,runs,pos,D=timeline(k,L);n=len(seq)
    r=np.random.default_rng([758,k,1])
    x=r.normal(size=(n,2,4,4,12))
    z,h,_=sensors(net,u,m,x.reshape(-1,4,12))
    y=np.einsum('nmai,ni->nma',h.reshape(n,2,4,32),D[seq])
    # Contracts are scored only after the actions have been determined.
    return F,C,(z-mu).reshape(n,2,4,72),y,.15*r.normal(size=n),seq,age,log,net,u,m,mu,D
def contracts(k,N,net,u,m,mu):
    r=np.random.default_rng([758,k,2])
    x=r.normal(size=(N,4,2,4,12));a=r.normal(size=(N,4,2));a/=np.linalg.norm(a,axis=2,keepdims=True)
    fee=.4*r.random((N,4))
    z,h,_=sensors(net,u,m,x.reshape(-1,4,12))
    def mix(b):return (b.reshape(N,4,2,-1)*a[...,None]).sum(2)
    return x,a,fee,mix(z-mu),mix(h)
def run(k):
    F,C,z,y,noise,seq,age,log,net,u,m,mu,D=stream(k)
    ids=seq[7::8];N=len(ids)
    x,a,fee,Z,H=contracts(k,N,net,u,m,mu)
    events=[];l=Reader(F,C,events);P=[];A=[];W=[];p=[]
    for t in range(N):
        sl=slice(t*8,t*8+8)
        out,act,w=l.step(t,z[sl],y[sl],noise[sl])
        P.append(out);A.append(act);W.append(w)
        p.append(l.read(Z[t],fee[t]))
    p=np.array(p)
    target=np.stack([(H*D[np.minimum(ids+j,159),None]).sum(-1)-fee for j in (1,2)],1)
    target[ids>=158]=np.nan
    for key,v in [('practice',log.astype('uint8')),('time',np.column_stack([seq,age,noise])),('pred',p),('truth',target),('acting',np.vstack(P)),('actions',np.vstack(A)),('weights',W),('effects',y)]:
        np.save(here/f'{key}{k}.npy',v)
    pick=p.argmax(3);R=target.max(2)[:,:,None]-np.take_along_axis(target,pick,axis=2)
    scores=[];data=[]
    for mask in [(ids>=80)&(ids<158),ids<40]:
        for j in range(2):
            sel=np.flatnonzero(mask);scores.append(R[mask,j].mean(0))
            def ex(i):return dict(i=int(i),x=x[i],a=a[i],fee=fee[i],z=Z[i],pred=p[i,j],true=target[i,j],pick=pick[i,j],acting=P[i],settings=z[8*i],outcome=y[8*i])
            data.append([ex(sel[0]),ex(sel[R[sel,j,0].argmax()])])
    cost=np.stack(scores)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,2],events=events),cost
def stats(a):
    idx=np.random.default_rng([758,1]).integers(0,12,(50000,12))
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
