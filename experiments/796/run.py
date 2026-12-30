import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r796.unit import *
names=['Select','Forced','Direct','Random','Offset','Known']
def sheets(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    raw=(here.parent/'618/corpus.txt').read_bytes()[25088*k:25088*(k+1)]
    return pix[k,:1024]/255,np.unpackbits(np.frombuffer(raw,np.uint8)).reshape(1024,14,14)
def move(y,key):
    r,c=np.moveaxis(y,-1,0)
    warp=np.stack([r,np.where(r%2,7-c,c)],-1)
    turn=np.stack([c,7-r],-1)
    delta=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0],[0,0]])[key]
    return np.where((key==5)[...,None,None],warp,np.where((key==4)[...,None,None],turn,y+delta[...,None,:]))
def scene(k):
    r=np.random.default_rng([796,k]);order=r.permutation(6);pos=np.indices((8,8)).reshape(2,-1).T[r.permutation(64)]
    inv=np.full((28,28),-1);inv[tuple((pos+10).T)]=np.arange(64)
    def noise(x):return (x+r.normal(0,.04,x.shape)).clip(0,1)
    ink,text=[v.reshape(256,2,2,14,14).transpose(0,1,3,2,4).reshape(256,28,28) for v in sheets(k)]
    def cases(S,p,test=False):
        n=len(p);ix=np.arange(n) if test else r.integers(128,size=n)
        b=np.full((n,1,2),10) if test else r.integers(p.shape[-1],21-p.shape[-1],size=(n,1,2))
        x=noise(S[ix[:,None],*(b+pos).transpose(2,0,1)])
        y=np.broadcast_to(pos,p.shape[:2]+pos.shape)
        for key in order[p].transpose(2,0,1)[::-1]:y=move(y,key)
        row,col=np.moveaxis(y+b[:,None],-1,0)
        truth=S[ix[:,None,None],row,col]
        if test:return x,p,r.integers(64,size=n),truth,inv[row,col]
        return x,p,noise(truth)
    train=[];tests=[]
    for S in (ink[:128],text[128:]):
        train.append(tuple(cases(S,r.integers(6,size=(n,1,h))) for n,h in [(3072,1),(384,1),(384,4)]))
    for S in (ink[128:],text[:128]):
        for warp in [0,1]:
            p=order.argsort()[r.integers(5,size=(128,4,6))]
            if warp:np.put_along_axis(p,r.integers(6,size=(128,4,1)),order.argsort()[5],2)
            tests.append(cases(S,p,True))
    return train,tests,order,pos,r.integers(15)
def run(k):
    train,tests,order,pos,rand=scene(k)
    links=[Wide(64) for _ in range(6)];total=Wide(64)
    logs=[];data=[];cost=[];states=[]
    for (x0,p0,y0),one,long in train:
        for a,x,y in zip(p0[:,0,0],x0,y0[:,0]):
            links[a].add(x,y);total.add(x,y)
        m=np.stack([f.mapping() for f in links]);mu=total.mean()
        frames,L,D=proposals(m,mu,[one,long])
        best,wrong=L.argmin(0);gate=D>.01
        states.append(np.column_stack([L,D.reshape(15,-1)]))
        for x,p,q,y,src in tests:
            idx=np.arange(128)
            def chosen(i,j):return decode(frames[i],m,p,gate[i,j])
            maps=[chosen(best,0),frames[best].decode(p),chain(p,m),chosen(rand,0),chosen(wrong,1),src]
            pred=np.stack([read(x,M,mu) for M in maps],1);logs.append(pred)
            pay=y[idx,:,q];pick=pred[idx,:,:,q].argmax(2)
            regret=pay.max(1)[:,None]-np.take_along_axis(pay,pick,1)
            err=(pred-y[:,None])**2
            for j,score in enumerate([regret,err.mean((2,3))]):
                cost.append(score.mean(0))
                def ex(i):
                    h=q[i] if not j else err[i,0].sum(0).argmax()
                    return dict(t=i,x=x[i],p=p[i],q=h,pred=pred[i,:,:,h],true=y[i,:,h],ok=np.ones(4,bool),group=groups[best],gate=gate[best,0])
                data.append([ex(0),ex(score[:,0].argmax())])
    np.save(here/f'raw{k}.npy',logs);np.save(here/f'state{k}.npy',states)
    cost=np.array(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([796,1]).integers(0,12,(50000,12))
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
