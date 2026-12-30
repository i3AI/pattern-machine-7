import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r798.unit import *
names=['Request','Random','Shift','Direct','Full','Known']
def sheets(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    raw=(here.parent/'618/corpus.txt').read_bytes()[25088*k:25088*(k+1)]
    return pix[k,:1024]/255,np.unpackbits(np.frombuffer(raw,np.uint8)).reshape(1024,14,14)
def actions(k,size):
    r=np.random.default_rng([797,k,size]);n=size+size//2+1
    order=r.permutation(n);pos=np.indices((8,8)).reshape(2,-1).T[r.permutation(64)]
    slides=np.array([[1,0],[-1,0],[0,1],[0,-1],[1,1],[1,-1],[-1,1],[-1,-1]])[:size]
    shifts=np.vstack([slides,slides[r.permutation(size)[:size//2]],np.zeros((1,2),int)])[order]
    return r,order,pos,shifts
def scene(k,size):
    r,order,pos,shifts=actions(k,size);n=len(order)
    def move(y,key):
        a,b=np.moveaxis(y,-1,0);op=order[key][...,None]
        z=np.stack([np.where(op>=size,b,a),np.where(op>=size,7-a,b)],-1)+shifts[key][...,None,:]
        return np.where((op==n-1)[...,None],np.stack([a,np.where(a%2,7-b,b)],-1),z)
    inv=np.full((28,28),-1);inv[tuple((pos+10).T)]=np.arange(64)
    def noise(x):return (x+r.normal(0,.04,x.shape)).clip(0,1)
    ink,text=[v.reshape(256,2,2,14,14).transpose(0,1,3,2,4).reshape(256,28,28) for v in sheets(k)]
    def cases(S,p,test=False):
        n=len(p);ix=np.arange(n) if test else r.integers(128,size=n)
        b=np.full((n,1,2),10) if test else r.integers(p.shape[-1],21-p.shape[-1],size=(n,1,2))
        x=noise(S[ix[:,None],*(b+pos).transpose(2,0,1)])
        y=np.broadcast_to(pos,p.shape[:2]+pos.shape)
        for key in p.transpose(2,0,1)[::-1]:y=move(y,key)
        row,col=np.moveaxis(y+b[:,None],-1,0)
        truth=S[ix[:,None,None],row,col]
        if test:return x,p,r.integers(64,size=n),truth,inv[row,col]
        return x,p,noise(truth)
    train=[];tests=[]
    for S in (ink[:128],text[128:]):
        train.append(tuple(cases(S,r.permutation(np.tile(np.arange(n),L))[:,None,None]) for L in [768,96]))
    for S in (ink[128:],text[:128]):
        p=r.integers(size,size=(128,4,6));p[:,:,0]=r.integers(size,n-1,size=(128,4));p[::2,:,1]=n-1
        p=np.take_along_axis(p,r.random(p.shape).argsort(2),2)
        tests.append(cases(S,order.argsort()[p],True))
    return train,tests,order,pos,r.permutation(n)

def run(k):
    train,tests,order,pos,rand=scene(k,8)
    r=np.random.default_rng([798,k]);S=Model(13);F=Model(13)
    logs=[];data=[];cost=[];states=[];ix=np.arange(128)
    for practice,check in train:
        for model,width in [(S,24),(F,64)]:
            model.add(*partial(practice,r,width))
            model.fit(partial(check,r,width))
        states.append(np.stack([np.column_stack([f.m,f.group,f.gate]) for f in (S,F)]))
        for x,p,q,y,src in tests:
            targets=y[ix,:,q];M=methods(S,F,p,q,src)
            opt=r.random((128,64)).argsort(1)
            A=np.stack([inspect(M[:,j],opt,mode) for j,mode in enumerate(names)],1)
            V=x[ix[:,None,None],A]
            pred=np.stack([answer(M[:,j],A[:,j],V[:,j],(F if j==4 else S).mu[q]) for j in range(6)],1)
            pick=pred.argmax(2)
            logs.append(np.concatenate([M,A,V,pred],2))
            for score in [targets.max(1)[:,None]-np.take_along_axis(targets,pick,1),((pred-targets[:,None])**2).mean(2)]:
                cost.append(score.mean(0))
                def ex(i):
                    return dict(t=i,x=V[i],p=p[i],q=q[i],pred=pred[i],true=targets[i],ok=np.ones(4,bool),a=A[i],src=M[i])
                data.append([ex(0),ex(score[:,0].argmax())])
    np.save(here/f'raw{k}.npy',logs);np.save(here/f'state{k}.npy',states)
    cost=np.array(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([798,1]).integers(0,12,(50000,12))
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
