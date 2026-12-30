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
def timeline(k,L):
    r=np.random.default_rng([751,k]);V=np.linalg.svd(L,full_matrices=True)[0][:,4:]
    bases=V@orth(r.normal(size=(28,8)))
    q=r.normal(size=(32,4));q/=np.linalg.norm(q,axis=1,keepdims=True)
    D=np.stack([bases[:,4*(j%2):4*(j%2)+4]@v for j,v in enumerate(q)])
    ids=np.r_[np.arange(16),np.column_stack([r.permutation(16),np.arange(16,32)]).ravel()]
    lens=r.integers(80,177,48);seq=np.repeat(np.arange(48),lens)
    seq=seq[:len(seq)//8*8];age=np.arange(len(seq))-np.r_[0,np.cumsum(lens)][seq]
    x=r.normal(size=(len(seq),4,12))
    return seq,age,ids,D,x,.15*r.normal(size=len(seq))
from pm7.integrated.r753.unit import Actor
def stream(k):
    net,u,m,log,L,bank=start(k)
    mu,_,F,C=init(bank,k)
    seq,age,ids,D,first,noise=timeline(k,L);n=len(seq)
    r=np.random.default_rng([753,k])
    x=np.concatenate([first[:,None],r.normal(size=(n,7,4,12))],1).reshape(n,2,4,4,12)
    z,h,_=sensors(net,u,m,x.reshape(-1,4,12))
    y=np.einsum('nmai,ni->nma',h.reshape(n,2,4,32),D[ids[seq]])
    return net,u,m,mu,D,F,C,x,(z-mu).reshape(n,2,4,72),y,noise,seq,age,log,r.integers(4,size=n)
from pm7.integrated.r754.unit import positions,step
import base64,zlib,copy
def digits(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,196)
    I=pix[k,np.random.default_rng([750,k]).permutation(3072)[:376]]/255
    ref=I[:24].mean(0);scale=np.sqrt(((I[:24]-ref)**2).mean())
    return I[312:],ref,scale
def schedule(r,n):
    lens=r.integers(80,177,n);seq=np.repeat(np.arange(n),lens)
    seq=seq[:len(seq)//8*8]
    return seq,np.arange(len(seq))-np.r_[0,np.cumsum(lens)][seq]
def domains(k,net,u,m,mu,D,F):
    r=np.random.default_rng([754,k]);I,ref,scale=digits(k)
    seq,age=schedule(r,64)
    pix=r.random((len(seq),2,196)).argsort(-1)[:,:,:4]
    y=((I-ref)/scale)[seq[:,None,None],pix]
    yield pix,positions(F)[pix],y,.15*r.normal(size=len(seq)),seq,age,r.integers(4,size=len(seq))
    ids=r.permutation(16);seq,age=schedule(r,16)
    x=r.normal(size=(len(seq),2,4,4,12));z,h,_=sensors(net,u,m,x.reshape(-1,4,12))
    y=np.einsum('nmai,ni->nma',h.reshape(len(seq),2,4,32),D[ids[seq]])
    yield x,(z-mu).reshape(len(seq),2,4,72),y,.15*r.normal(size=len(seq)),seq+64,age,r.integers(4,size=len(seq))
def slices(seq,age):
    return [(seq>=32)&(seq<64),(seq>=64)&(seq<68),seq>=68,(seq>=64)&(age>=16)&(age<48),seq<4,seq>=64]
from pm7.integrated.r755.unit import Agent as ArchiveActor
names=['Retrieve','Sample','Shuffle','Recent','Fresh','Split']
def run(k):
    net,u,m,mu,D,F,C,x,z,y,noise,seq,age,log,rand=stream(k)
    np.save(here/f'practice{k}.npy',log.astype(np.uint8))
    logs=[[] for _ in range(3)]
    units=[ArchiveActor(F,C,s,k,logs[i]) for i,s in enumerate(names[:3])]+[Actor(F,C,'Act')]
    first=[]
    for t in range(len(seq)//8):
        j=8*t;sl=slice(j,j+8)
        first.append(step(units,t,z[sl],y[sl],noise[sl],rand[sl],t>0 and seq[j]!=seq[j-8])[0])
    np.save(here/f'first{k}.npy',np.vstack(first).astype(np.uint8))
    t0=t+1;paused=copy.deepcopy(units[3]);units[4:6]=[Actor(F,C,'Act'),Actor(F,C,'Act')]
    A=[];P=[];W=[];tt=[];Y=[];Z=[];XX=[];mem=[]
    for d,(x,z,y,noise,seq,age,rand) in enumerate(domains(k,net,u,m,mu,D,F)):
        if d:units[4:6]=[Actor(F,C,'Act'),paused]
        XX.extend(x);Y.append(y);Z.append(z);tt.append(np.column_stack([seq,age,noise,rand]))
        for j in range(0,len(seq),8):
            sl=slice(j,j+8)
            a,p,w=step(units,t0,z[sl],y[sl],noise[sl],rand[sl],j==0 or seq[j]!=seq[j-8])
            t0+=1;A.append(a);P.append(p);W.extend([w]*8)
            mem.append([len(u.unit.cuts) for u in units])
    seq,age,noise,rand=np.vstack(tt).T;z=np.vstack(Z);y=np.vstack(Y)
    A=np.vstack(A);P=np.vstack(P);W=np.array(W)
    R=y.max(2)[:,None,:]-np.take_along_axis(y[:,None],A[:,:,:,None],axis=3)[:,:,:,0]
    e=np.concatenate([R,((P[:,:,1]-y[:,None,1])**2).mean(2)[:,:,None]],2)
    for key,v in [('actions',A.astype('uint8')),('pred',P),('truth',y),('weights',W),('time',np.vstack(tt)),('cuts',np.array(mem))]:
        np.save(here/f'{key}{k}.npy',v)
    data=[];scores=[];I,ref,scale=digits(k)
    for mask in slices(seq,age):
        sel=np.flatnonzero(mask);scores.extend(e[mask].mean(0).T)
        def ex(i):return dict(i=int(i),age=int(age[i]),x=XX[i],image=I[int(seq[i])] if seq[i]<64 else None,z=z[i],true=y[i],pred=P[i],pick=A[i],w=W[i],noise=noise[i])
        data.append([ex(sel[0]),ex(sel[e[sel,0,0].argmax()])])
    cost=np.stack(scores)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,3],logs=logs,tstart=len(first),starts=np.flatnonzero(age==0)),cost
def stats(a):
    idx=np.random.default_rng([755,1]).integers(0,12,(50000,12))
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
