from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r671.system import make,Selector
def world(k,w):
    r=np.random.default_rng([671,k,w]);n=832*4
    rate=r.uniform(.02,.15,w);rate[:3]=[.04,.06,.04]
    f=r.integers(0,2,(n,w-2));f[:3072,:2]=np.array([[0,0],[1,0],[0,1]])[r.integers(3,size=3072)];f[3072:,:2]=1
    f[:,2]=(f[0,2]+np.cumsum(r.random(n)<.02))%2
    f[1:,4:6]=f[:-1,:1]^(r.random((n-1,2))<.10)
    order=r.permutation(12);bank=.25+2.*f[:,:12];bank[:,3]*=2
    flips=r.random((832*264,w))<rate;flips[0]=r.random(w)<.5
    s=(1.-2*(np.cumsum(flips,0,dtype=np.uint8)%2)).reshape(832,264,w)
    s[:,:,2:]*=.5+f.reshape(832,4,-1)[:,np.minimum(np.arange(264)//64,3)]
    x=s@np.linalg.qr(r.normal(size=(w,w)))[0]+.06*r.normal(size=s.shape)
    return x,s[:,:,:3].copy(),bank[:,order].reshape(832,4,12),order
def trial(k,w):
    X,C,B,order=world(k,w);sel=Selector(12)
    for row in B[:256]:sel.observe(row)
    rank=sel.rank();picks=[*rank.argmax(1),np.random.default_rng([671,k,w,1]).integers(12),rank[0].argmax(),order.argmin()]
    nets,raw=make(k,w,picks);H=np.zeros((832,6,7));cases=[]
    for t,(x,c,v) in enumerate(zip(X,C,B)):
        target=np.column_stack([c[h:h+256,j] for j in (0,1) for h in (2,8)])
        q=c[4:260,2:3];rp=x[:256]@raw.w
        out={u:u.predict(x,t) for u in set(nets)}
        for i,u in enumerate(nets):
            a,now,p,L=out[u]
            for l in (0,1):H[t,l*2:l*2+2,i]=((p[:,l]-target)**2).reshape(256,2,2).mean((0,2))
            if t>=256:H[t,4,i]=np.mean((a[3][:,0]-v[:,picks[i]])**2)
            if t>=512:H[t,5,i]=np.mean((a[4]-q)**2)
        H[t,:4,6]=np.tile((target**2).reshape(256,2,2).mean((0,2)),2)
        H[t,4,6]=np.mean(q**2);H[t,5,6]=np.mean((rp-q)**2)
        if t>=512:
            err=(out[nets[0]][0][4]-q)[:,0]**2;j=int(err.argmax())
            if t%128==0 or err[j]>best:
                def sample(l):
                    b=l//64;io=[]
                    for u in nets:
                        a,now,p,L=out[u]
                        io.append(dict(z=a[0][l],fast=p[l],now=now[l],a=a[2][b],slow=a[3][b,0],probe=a[4][l,0],latent=[L[h][l] for h in [0,3]],truth=x[[l+2,l+8]]@u.net.sender.w))
                    return dict(t=t,j=l,x=x[l],future=x[[l+2,l+8]],current=c[l,:2],target=target[l],q=q[l,0],bank=v[b],raw=rp[l,0],io=io)
                if t%128==0:cases.extend([sample(0),sample(j)])
                else:cases[-1]=sample(j)
                best=err[j]
        if t<768:
            for u,result in out.items():u.update(t,x,result[0],target,v[:,picks[nets.index(u)],None],q)
            if t>=512:raw.update(x[:256],np.sign(q-rp))
    def rows(a):
        z=H[a].mean(0);return np.vstack([z[5],z[:5]])
    return dict(cases=cases,picks=picks,rank=rank,order=order),H,np.vstack([rows(slice(t,e)) for t,e in [(768,832),(608,640),(736,768)]])
def run(k):
    cases,H,cost=zip(*(trial(k,w) for w in (24,64)));cost=np.vstack(cost)
    return dict(k=k,cost=cost,data=cases,win=cost[:,0]<cost[:,4]),np.stack(H)
def stats(rows):
    idx=np.random.default_rng([671,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

