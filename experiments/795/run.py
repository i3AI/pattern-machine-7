import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r795.unit import Wide,chain,embed,Frame
names=['Frame','Chain','Smooth','Shuffle','No turn','Known']
def sheets(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    raw=(here.parent/'618/corpus.txt').read_bytes()[25088*k:25088*(k+1)]
    return pix[k,:1024]/255,np.unpackbits(np.frombuffer(raw,np.uint8)).reshape(1024,14,14)
def scene(k,w):
    n=w*w;r=np.random.default_rng([795,k,w]);order=r.permutation(5)
    pos=np.indices((w,w)).reshape(2,-1).T[r.permutation(n)]
    def noise(x):return (x+r.normal(0,.04,x.shape)).clip(0,1)
    def move(y,key):
        return np.where((key==4)[...,None,None],np.stack([y[...,1],w-1-y[...,0]],-1),y+np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]])[key][...,None,:])
    ink,text=[v.reshape(256,2,2,14,14).transpose(0,1,3,2,4).reshape(256,28,28) for v in sheets(k)]
    train=[];tests=[];off=(28-w)//2;inv=np.full((28,28),-1);inv[tuple((pos+off).T)]=np.arange(n)
    for s in [ink[:128],text[128:]]:
        idx=r.integers(128,size=(2048,1));base=r.integers(1,28-w,size=(2048,1,2));a=r.integers(5,size=2048)
        def obs(y):
            row,col=np.moveaxis(base+y,-1,0)
            return noise(s[idx,row,col])
        train.append((a,obs(pos),obs(move(pos,order[a]))))
    for h in (4,8):
        for s in [ink[128:],text[:128]]:
            p=r.integers(5,size=(128,4,h));p[:,:,1]=p[:,:,0];q=r.integers(n,size=128)
            x=noise(s[np.arange(128)[:,None],pos[:,0]+off,pos[:,1]+off])
            y=np.broadcast_to(pos,(128,4,n,2));stay=np.ones(y.shape[:-1],bool)
            for key in np.moveaxis(order[p],2,0)[::-1]:
                y=move(y,key);stay&=((y>=0)&(y<w)).all(-1)
            row,col=np.moveaxis(y+off,-1,0)
            tests.append((x,p,q,s[np.arange(128)[:,None,None],row,col],inv[row,col],stay))
    return train,tests,pos,order,r.permutation(n)
def run(k):
    logs=[];cost=[];data=[]
    for w in [6,12]:
        train,tests,pos,order,shuffle=scene(k,w)
        turn=np.flatnonzero(order==4)[0]
        links=[Wide(w*w) for _ in range(5)];total=Wide(w*w);logs=[];states=[]
        for a,B,C in train:
            for key,b,c in zip(a,B,C):
                links[key].add(b,c);total.add(b,c)
            m=np.stack([link.mapping() for link in links]);z=embed(m,turn)
            f=Frame(z,m);smooth=Frame(embed(m,turn,True),m);bad=Frame(z[shuffle],m)
            off=Frame(z,m);off.T[turn]=np.eye(3)
            states.append(np.column_stack([m.T,z]))
            for x,p,q,y,src,stay in tests:
                maps=[f.decode(p),chain(p,m),smooth.decode(p),bad.decode(p),off.decode(p),src]
                pred=np.stack([np.where(M>=0,x[np.arange(128)[:,None,None],M],total.mean()) for M in maps],1)
                logs.append(pred)
                iy=np.arange(128);pay=y[iy,:,q]
                pick=pred[iy,:,:,q].argmax(2)
                regret=pay.max(1)[:,None]-np.take_along_axis(pay,pick,1)
                for z,mask in enumerate([None,(src>=0)&~stay]):
                    if z==0:
                        score=regret;cost.append(regret.mean(0));ch=q
                    else:
                        err=(pred-y[:,None])**2*mask[:,None]
                        cost.append(err.sum((0,2,3))/mask.sum())
                        score=err.sum((2,3))/np.maximum(1,mask.sum((1,2)))[:,None]
                        ch=err[:,0].sum(1).argmax(1)
                        fallback=mask.any(1).argmax(1)
                        ch=np.where(mask[iy,:,ch].any(1),ch,fallback)
                    def ex(i):
                        h=ch[i]
                        return dict(t=i,x=x[i],p=p[i],q=h,pred=pred[i,:,:,h],true=y[i,:,h],ok=np.ones(4,bool) if z==0 else mask[i,:,h])
                    first=0 if z==0 else np.flatnonzero(mask.any((1,2)))[0]
                    data.append([ex(first),ex(np.argmax(score[:,0]))])
        np.save(here/f'raw{k}_{w}.npy',logs)
        np.save(here/f'state{k}_{w}.npy',states)
    cost=np.array(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([795,1]).integers(0,12,(50000,12))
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
