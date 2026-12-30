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
groups=[np.r_[6:12,18:24],np.r_[36:42,60:66],np.r_[24:36,48:60]]
def summarize(e):
    return np.stack([e[g].mean((0,1)) for g in groups]).reshape(12,6)
def run(k):
    net,u,m,log,L,bank=start(k)
    np.save(here/f'practice{k}.npy',log.astype(np.uint8))
    ids,D,x,z,T,X,Y=sample(k,net,u,m,L);mch=Memory(bank,k)
    z-=mch.mu;X-=mch.mu
    coef=[];weights=[]
    for i,f in enumerate(ids):
        out=[mch.predict(X[i,:n],Y[i,:n],f) for n in [16,128]]
        coef.append([v[0] for v in out]);weights.append([v[1] for v in out])
        mch.store(coef[-1][-1],f)
    coef=np.array(coef);weights=np.array(weights)
    np.save(here/f'coef{k}.npy',coef)
    p=np.einsum('nd,tabd->tnab',z,coef,optimize=True)
    y=T.T[:,:,None,None]
    e=np.stack([np.maximum(y,0)-np.where(p>0,y,0),(p-y)**2],3)
    cases=[]
    for g in groups:
        for j,n in enumerate([16,128]):
            def ex(i,l):
                return dict(i=int(i),j=int(l),x=x[l],z=z[l],y=Y[i,:n],true=T[l,i],pred=p[i,l,j],w=weights[i,j])
            i,l=np.unravel_index(e[g,:,j,0,0].argmax(),(len(g),256))
            cases.append([ex(g[0],0),ex(g[i],l)])
    cost=summarize(e);loss=e.mean(1)
    return dict(k=k,data=cases,cost=cost,win=cost[:,0]<cost[:,1],weights=weights),loss
def stats(a):
    idx=np.random.default_rng([748,1]).integers(0,12,(50000,12))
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
