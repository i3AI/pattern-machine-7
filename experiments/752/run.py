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
from pm7.integrated.r752.unit import Pair,frame
def timeline(k,L):
    r=np.random.default_rng([752,k]);V=np.linalg.svd(L,full_matrices=True)[0][:,4:]
    D=(V@orth(r.normal(size=(28,8)))).T
    def cycle():
        a=r.permutation(8)
        return np.roll(a,-1)[np.argsort(a)]
    A=cycle();B=cycle()
    while np.any(A==B):B=cycle()
    ids=[0]
    for t in range(1,120):
        q=ids[-1]
        ids.append(A[q] if t<48 else B[q] if t<96 else (q+r.integers(1,8))%8)
    lens=r.integers(80,177,120);seq=np.repeat(np.arange(120),lens)
    seq=seq[:len(seq)//8*8];age=np.arange(len(seq))-np.r_[0,np.cumsum(lens)][seq]
    x=r.normal(size=(len(seq),4,12))
    return seq,age,np.array(ids),D,x,.15*r.normal(size=len(seq))
def stream(k):
    net,u,m,log,L,bank=start(k)
    mu,_,F,C=init(bank,k)
    seq,age,ids,D,x,noise=timeline(k,L)
    z,h,_=sensors(net,u,m,x)
    y=(h*D[ids[seq]]).sum(1)
    return F,C,x,z-mu,y,y+noise,seq,age,log
def slices(seq,age):
    early=(age>=8)&(age<32)
    return [(seq>=24)&(seq<48)&early,(seq>=72)&(seq<96)&early,seq>=96,seq>=0]
def measure(p,y,masks):
    T=y[:,None];e=np.stack([np.maximum(T,0)-(p>0)*T,(p-T)**2])
    return np.vstack([e[:,mask].mean(1) for mask in masks]),e
names=['Repeat','NoTop','Copy','Static','Shuffle','Clock','Told']
def run(k):
    F,C,x,z,y,v,seq,age,log=stream(k)
    np.save(here/f'practice{k}.npy',log.astype(np.uint8))
    T=frame(C)
    units=[Pair(F,C,'Infer',['Repeat','Copy','Static','Shuffle'],k,T),Pair(F,C,'Window',['Repeat'],k,T),Pair(F,C,'Told',['Repeat'],k,T)]
    pred=[];wt=[]
    for t in range(len(z)//8):
        j=t*8;X=z[j:j+8];change=t>0 and seq[j]!=seq[j-8]
        out=[l.issue(X,t,change) for l in units]
        a=out[0][1]+out[1][1]+out[2][1]
        a.insert(1,(out[0][0],0.))
        pred.append(np.column_stack([b for b,w in a]));wt.extend([[w for b,w in a]]*8)
        for l in units:l.learn(X,v[j:j+8],t)
    p=np.vstack(pred);w=np.array(wt)
    trace=np.column_stack([seq,age,y,v,p,w])
    np.save(here/f'trace{k}.npy',trace)
    masks=slices(seq,age);cost,e=measure(p,y,masks);data=[]
    for mask in masks:
        sel=np.flatnonzero(mask)
        def ex(i):return dict(i=int(i),age=int(age[i]),x=x[i],z=z[i],true=y[i],obs=v[i],pred=p[i],w=w[i])
        data.append([ex(sel[0]),ex(sel[e[0,sel,0].argmax()])])
    cuts=[l.fast.cuts for l in units]
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1],cuts=[cuts[0]]*5+cuts[1:],upper=[h.cuts for l in units for h in l.top],starts=np.flatnonzero(age==0)),cost
def stats(a):
    idx=np.random.default_rng([752,1]).integers(0,12,(50000,12))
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
