from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r692.unit import Net
import copy,base64,zlib
def streams(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    r=np.random.default_rng([692,k])
    img=pix[k,r.permutation(3072)[:2048]].reshape(128,16,14,14).transpose(0,2,1,3).reshape(1792,16,14)/127.5-1
    img*=np.repeat(np.random.default_rng([692,k,4]).choice([-1,1],(128,16,1)),14,axis=0)
    src=r.permutation([0,1]*7);sign=r.choice([-1,1],14)
    s=r.choice([-1,1],(1792,16,2));mask=r.random(s.shape)<[.04,.22];mask[0]=True
    z=s[np.maximum.accumulate(mask*np.arange(1792)[:,None,None],0),np.arange(16)[:,None],np.arange(2)]
    sig=z[:,:,src]*sign*np.where(r.random(img.shape)<.9,1,-1)
    def observe(v):
        x=np.argsort(r.random(v.shape),axis=2)[:,:,:2]
        h=r.integers(2,size=x.shape)
        clean=np.take_along_axis(v,x,axis=2)
        y=clean+np.where(h,1,.1)*r.normal(size=x.shape)
        return [tuple(q[a:a+896] for q in (v,x,h,clean,y)) for a in (0,896)]
    G=np.random.default_rng([692,k,3]).normal(size=(32,14));G/=np.linalg.norm(G,axis=1,keepdims=True)
    return [observe(sig),observe(img)],G
def play(net,stream,G):
    V,X,H,C,Y=stream;scores=[];cases=[];route=[];worst=-1
    for t,(x,h,c,y) in enumerate(zip(X,H,C,Y)):
        route.append(net.use.copy())
        p,f,rec=net.issue(x,y,h)
        if t<895:
            missing=(p-V[t])**2;missing[:,np.arange(16)[:,None],x]=0
            future=(f-V[t+1])**2
            truth=V[t+1]@G.T
            action=np.where(f@G.T>=0,1,-1)
            regret=abs(truth)-action*truth
            scores.append(np.stack([missing.sum((1,2))/192,future.mean((1,2)),regret.mean((1,2))]))
            def sample(i,j):
                return dict(t=t,i=int(i),j=int(j),x=x[i],h=h[i],y=y[i],actual=V[t,i],next=V[t+1,i],p=p[:,i],f=f[:,i],rec=rec[:,i],use=net.use.copy(),strength=net.score.copy(),goal=G[j],action=action[:,i,j],loss=regret[:,i,j])
            if t==0:cases.append(sample(0,0))
            if t==894:cases.append(sample(0,0))
            if regret[0].max()>worst:
                bad=sample(*np.unravel_index(regret[0].argmax(),(16,32)));worst=regret[0].max()
        net.learn(x,y,h,c)
    return np.stack(scores),cases+[bad],np.stack(route)
def run(k):
    streams_,G=streams(k);data=[];scores=[]
    for a in range(2):
        net=Net(k);s=[];d=[];r=[]
        for j,stream in enumerate((streams_[a][0],streams_[1-a][0],streams_[a][1],streams_[a][1])):
            if j==2:net.restore(ref)
            net.use[3]=int(j==1)
            loss,ex,q=play(net if j<3 else ref,stream,G)
            if j==0:ref=copy.deepcopy(net)
            r.append(q);s.append(loss);d.append(ex)
        data.append(dict(cases=d,route=r));scores.append(s)
    scores=np.array(scores);cost=np.stack([scores[:,:,:64].mean(2),scores[:,:,639:].mean(2)],2).reshape(-1,7)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),scores
def stats(rows):
    idx=np.random.default_rng([692,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

