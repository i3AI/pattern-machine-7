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
from pm7.integrated.r748.unit import Memory
def sample(k,net,u,m,L):
    r=np.random.default_rng([748,k])
    v=np.linalg.svd(L,full_matrices=True)[0]
    frame=np.column_stack([v[:,:4],v[:,4:]@orth(r.normal(size=(28,8)))])
    ids=np.repeat([1,2,0,1,0,2],12);D=[]
    for f in ids:
        q=r.normal(size=4);D.append(frame[:,4*f:4*f+4]@(q/np.linalg.norm(q)))
    D=np.stack(D)
    x=r.normal(size=(256,4,12));z,h,_=sensors(net,u,m,x)
    a=r.normal(size=(72*128,4,12));p,y,_=sensors(net,u,m,a)
    Y=np.einsum('nij,nj->ni',y.reshape(72,128,32),D)+.15*r.normal(size=(72,128))
    return ids,D,x,z,h@D.T,p.reshape(72,128,72),Y
from pm7.integrated.r749.unit import init,responses,group,infer,posterior
def archive(k):
    net,u,m,log,L,bank=start(k)
    ids,D,x,z,T,X,Y=sample(k,net,u,m,L)
    initial=init(bank,k);mu,O,F,C=initial
    B=np.stack([posterior(F,a-mu,b)[0] for a,b in zip(X,Y)])
    r=np.random.default_rng([749,k]);idx=r.permutation(72)
    ids0=ids[idx];B=B[idx]
    x=r.normal(size=(256,4,12));U=sensors(net,u,m,x)[0]-mu
    families=r.permutation(np.repeat(np.arange(3),24))
    bases=[orth(D[ids==f].T)[:,:4] for f in range(3)]
    new=[]
    for f in families:
        q=r.normal(size=4);new.append(bases[f]@(q/np.linalg.norm(q)))
    new=np.stack(new)
    a=r.normal(size=(72*16,4,12));z,h,_=sensors(net,u,m,a)
    Y=np.einsum('nij,nj->ni',h.reshape(72,16,32),new)+.15*r.normal(size=(72,16))
    x=r.normal(size=(256,4,12));tz,h,_=sensors(net,u,m,x)
    return initial,B,U,ids0,z.reshape(72,16,72)-mu,Y,families,x,tz-mu,h@new.T,r,idx
def purity(tags,ids):
    i,j=np.triu_indices(len(tags),1);g=tags[i]==tags[j]
    return float((ids[i][g]==ids[j][g]).mean())
def run(k):
    initial,B,U,ids,X,Y,F,x,z,T,r,idx=archive(k)
    R=responses(B@U.T);g,c,d=group(R,k);shuffle=r.permutation(g)
    out=[infer(initial,B,U,R,g,shuffle,ids,a,b,f) for a,b,f in zip(X,Y,F)]
    coef=np.array([[b for b,w in row] for row in out]);p=np.einsum('nd,tjd->tnj',z,coef,optimize=True)
    np.save(here/f'coef{k}.npy',coef)
    y=T.T[:,:,None];reg=np.maximum(y,0)-np.where(p>0,y,0)
    scores=np.stack([reg,(p-y)**2],2).mean(1)
    data=[];cost=[]
    for sl in [F!=0,F==0]:
        cost.extend(scores[sl].mean(0))
        def ex(i,j):return dict(i=int(i),j=int(j),x=x[j],z=z[j],y=Y[i],true=T[j,i],pred=p[i,j],w=[v for b,v in out[i]])
        i,j=np.unravel_index(reg[sl,:,0].argmax(),(sl.sum(),256))
        data.append([ex(np.flatnonzero(sl)[0],0),ex(np.flatnonzero(sl)[i],j)])
    cost=np.stack(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1],tag=g,shuffled=shuffle,ids=ids,order=idx,test=F,purity=[purity(a,ids) for a in [g,shuffle]],cut=c,eig=d),scores
def stats(a):
    idx=np.random.default_rng([749,1]).integers(0,12,(50000,12))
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
