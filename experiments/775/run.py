import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r774.unit import Unit
from pm7.integrated.r775.unit import Narrow
sizes=[4,64]
def stream(k,n):
    r=np.random.default_rng([775,k,n])
    U=np.linalg.qr(r.normal(size=(n,8,8)))[0];a=r.normal(size=(n,8))
    for b in range(192):
        x=r.normal(size=(65,n,8));x[0]=a
        x[1:,:,2:]*=np.sqrt(1-.65**2)
        j=int(b<64)
        if b<128:x[1:,:,j]*=.6
        for t in range(1,65):
            x[t,:,2:]+=.65*x[t-1,:,2:]
            if b<128:x[t,:,j]+=.8*np.roll(x[t-1,:,1-j],1)
        a=x[-1];z=x.transpose(1,0,2)@U
        yield z[:,:64],z[:,1:],U[:,j],U[:,1-j]
def run(k):
    data=[];scores=[]
    for n in sizes:
        net=Unit(n);small=Narrow(k,n);loss=[];maps=[];directions=[];examples=[];returns=[]
        for b,(X,Y,u,v) in enumerate(stream(k,n)):
            B,C,D=net.fit()
            p,private,M,s,w,h=small.step(X,Y)
            assert np.allclose(B,M)
            pred=np.concatenate([p,private[None],(private+np.roll(X,1,0)@C[0])[None]])
            E=pred-Y;axis=np.einsum('mnti,ni->mnt',E,u)**2
            allerr=(E**2).mean(3)
            loss.append(np.stack([axis.mean((1,2)),allerr.mean((1,2))]))
            maps.append(np.stack([B,C[0]]))
            directions.append(np.stack([s,w]));returns.append(h[0])
            def ex(i,t):
                return dict(b=b,i=int(i),t=int(t),x=X[i,t],left=X[i-1,t],true=Y[i,t],pred=pred[:,i,t],axis=u[i],dirs=np.stack([s[:,i],w[:,i]],1),sender=s[:,i-1],reply=h[:,i,t])
            examples.append([ex(0,0),ex(*np.unravel_index(axis[0].argmax(),axis[0].shape)),ex(*np.unravel_index(allerr[0].argmax(),allerr[0].shape))])
            net.learn(X,Y)
        for key,val in [('loss',loss),('maps',maps),('directions',directions),('return',returns)]:np.save(here/f'{key}{n}_{k}.npy',val)
        loss=np.array(loss)
        for b,end in [(32,64),(96,128),(160,192),(64,72)]:
            for j in range(2):
                scores.append(loss[b:end,j].mean(0))
                def err(o):
                    e=o['pred'][0]-o['true']
                    return (e@o['axis'])**2 if not j else (e**2).mean()
                data.append([examples[b][0],max([z[j+1] for z in examples[b:end]],key=err)])
    cost=np.stack(scores)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,2]),cost
def stats(a):
    idx=np.random.default_rng([775,1]).integers(0,12,(50000,12))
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
