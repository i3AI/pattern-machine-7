from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r694.unit import Net
import copy,base64,zlib
def streams(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    r=np.random.default_rng([694,k])
    img=pix[k,r.permutation(3072)].reshape(192,16,14,14).transpose(0,2,1,3).reshape(2688,16,14)/127.5-1
    img=np.where(img>0,1.,-1.)
    img*=np.repeat(np.random.default_rng([694,k,4]).choice([-1,1],(192,16,1)),14,axis=0)
    src=r.permutation([0,1]*7);sign=r.choice([-1,1],14)
    s=r.choice([-1,1],(2688,16,2));mask=r.random(s.shape)<[.04,.22];mask[0]=True
    z=s[np.maximum.accumulate(mask*np.arange(2688)[:,None,None],0),np.arange(16)[:,None],np.arange(2)]
    sig=z[:,:,src]*sign*np.where(r.random(img.shape)<.9,1,-1)
    def observe(v):
        x=np.argsort(r.random(v.shape),axis=2)[:,:,:2]
        h=r.integers(2,size=x.shape)
        clean=np.take_along_axis(v,x,axis=2)
        y=clean+np.where(h,1,.1)*r.normal(size=x.shape)
        return v,x,h,clean,y
    G=np.random.default_rng([694,k,3]).normal(size=(32,14));G/=np.linalg.norm(G,axis=1,keepdims=True)
    r=np.random.default_rng([694,k,2])
    groups=r.permutation(16).reshape(4,4)
    ids=np.argsort(groups.ravel())//4
    pairs=np.vstack([groups[:,:2],np.stack([groups[:,2],np.roll(groups[:,3],1)],1)])
    mate=np.empty(16,int);mate[pairs]=pairs[:,::-1]
    config=r.integers(2,size=(192,4));config[:,3]=(config[:,:3].sum(1)+(np.arange(192)>=128))%2
    D=np.repeat(config[:,ids],14,axis=0)
    return observe(np.where(D[:,:,None],img,sig)),G,D,mate,ids,config
def run(k):
    (V,X,H,C,Y),G,D,mate,ids,config=streams(k)
    net=Net(k,mate);rel=ids==ids[mate];scores=[];cases=[];msg=[];worst=-1
    for t,(x,h,c,y) in enumerate(zip(X,H,C,Y)):
        if t%14==8:
            p=2*net.q[0]-1
            if t<1792:net.upper(p)
            else:
                if len(msg)==128:
                    orient=1 if (np.array(msg)*(2*D[8:1792:14]-1)).mean()>=0 else -1
                d=orient*(2*D[t]-1)
                z,q,w,M,R,dense=net.query(p,x,y,h,rel,d)
                missing=(z-V[t])**2;missing[:,np.arange(16)[:,None],x]=0
                future=(.8*z-V[t+1])**2
                truth=V[t+1]@G.T;action=np.where(z@G.T>=0,1,-1)
                regret=abs(truth)-action*truth
                L=np.stack([missing.sum(2)/12,future.mean(2),regret.mean(2),(q-(d>0))**2],2).transpose(1,2,0)
                scores.append(L)
                def sample(i,j):
                    return dict(t=t,i=int(i),j=int(j),x=x[i],h=h[i],y=y[i],actual=V[t,i],next=V[t+1,i],p=z[:,i],f=.8*z[:,i],use=q[:,i],goal=G[j],action=action[:,i,j],loss=regret[:,i,j],R=R[i])
                if not cases:
                    for b in (rel,~rel):cases.append(sample(np.where(b)[0][0],0))
                if L[:,0,0].max()>worst:bad=sample(L[:,0,0].argmax(),0);worst=L[:,0,0].max()
            msg.append(p)
        net.issue(x,y,h,D[t])
        net.learn(x,y,h,c,D[t],t<1792)
    scores=np.stack(scores)
    cost=np.vstack([scores[:,mask].mean((0,1)) for mask in [rel,~rel,np.ones(16,bool)]])
    return dict(k=k,data=cases+[bad],cost=cost,win=cost[:,0]<cost[:,1],msg=msg,orient=orient,W=w,dense=dense,coords=net.V,mate=mate,ids=ids,config=config,M=M),scores
def stats(rows):
    idx=np.random.default_rng([694,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

