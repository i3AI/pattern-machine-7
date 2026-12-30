from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r693.unit import Net
import copy,base64,zlib
def streams(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    r=np.random.default_rng([693,k])
    img=pix[k,r.permutation(3072)].reshape(192,16,14,14).transpose(0,2,1,3).reshape(2688,16,14)/127.5-1
    img*=np.repeat(np.random.default_rng([693,k,4]).choice([-1,1],(192,16,1)),14,axis=0)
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
    G=np.random.default_rng([693,k,3]).normal(size=(32,14));G/=np.linalg.norm(G,axis=1,keepdims=True)
    r=np.random.default_rng([693,k,2]);changes=r.random((2688,16))<1/112
    changes[0]=r.random(16)<.5;domain=changes.cumsum(0)%2
    times=np.arange(2688)[:,None];age=times-np.maximum.accumulate(times*changes,0)
    return observe(np.where(domain[:,:,None],img,sig)),G,domain,age
def run(k):
    (V,X,H,C,Y),G,D,age=streams(k);net=Net(k)
    scores=[];cases=[];route=[];worst=-1
    for t,(x,h,c,y) in enumerate(zip(X,H,C,Y)):
        p,f,rec,q=net.issue(x,y,h,D[t])
        route.append(q)
        if t==1792:saved=net.maps.copy()
        if 1792<=t<2687:
            missing=(p-V[t])**2;missing[:,np.arange(16)[:,None],x]=0
            future=(f-V[t+1])**2
            truth=V[t+1]@G.T;action=np.where(f@G.T>=0,1,-1)
            regret=abs(truth)-action*truth
            scores.append(np.stack([missing.sum(2)/12,future.mean(2),regret.mean(2)],2).transpose(1,2,0))
            def sample(i,j):
                return dict(t=t,i=int(i),j=int(j),x=x[i],h=h[i],y=y[i],actual=V[t,i],next=V[t+1,i],p=p[:,i],f=f[:,i],rec=rec[:,i],use=q[:,i],goal=G[j],action=action[:,i,j],loss=regret[:,i,j])
            if t==1792:cases.append(sample(0,0))
            if t==2686:cases.append(sample(0,0))
            if regret[0].max()>worst:
                bad=sample(*np.unravel_index(regret[0].argmax(),(16,32)));worst=regret[0].max()
        net.learn(x,y,h,c,D[t],t<1792)
    assert np.array_equal(net.maps,saved)
    scores=np.stack(scores);route=np.stack(route)
    acc=((route[:,0]>.5)==D)
    if acc[:1792].mean()<.5:acc=~acc
    A=age[1792:-1];d=D[1792:-1]
    masks=[A>=0,A<4,(A>=4)&(A<16),A>=16,d==0,d==1]
    cost=np.vstack([scores[m].mean(0) for m in masks])
    return dict(k=k,data=cases+[bad],cost=cost,win=cost[:,0]<cost[:,2],route=route[1792:-1,0,0],domain=d[:,0],acc=[acc[1792:-1][m].mean() for m in masks],counts=[m.sum() for m in masks]),scores
def stats(rows):
    idx=np.random.default_rng([693,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

