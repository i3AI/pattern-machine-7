import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r793.unit import Camera
names=['Compose','First','Reverse','Wrong','Table','Known','Prose only']
def sheets(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    raw=(here.parent/'618/corpus.txt').read_bytes()[25088*k:25088*(k+1)]
    return pix[k,:1024]/255,np.unpackbits(np.frombuffer(raw,np.uint8)).reshape(1024,14,14)
def env(k):
    r=np.random.default_rng([793,k])
    pos=np.indices((6,6)).reshape(2,-1).T[r.permutation(36)]+4
    steps=np.array([[1,0],[-1,0],[0,1],[0,-1]])[r.permutation(4)]
    def episode(sheet):
        a=r.integers(4,size=(512,4))
        for i in range(1,4):a[:,i]=(a[:,i-1]+r.integers(1,4,512))%4
        path=np.concatenate([np.zeros((512,1,2),int),steps[a].cumsum(1)],1)
        y=pos+path[:,:,None,:]
        train=(sheet[np.arange(512)[:,None,None],y[...,0],y[...,1]]+r.normal(0,.04,(512,5,36))).clip(0,1)
        idx=np.arange(512)+512
        x=(sheet[idx[:,None],pos[:,0],pos[:,1]]+r.normal(0,.04,(512,36))).clip(0,1)
        p=r.random((512,2,4)).argsort(2).transpose(0,2,1).repeat(2,axis=2)
        q=r.integers(36,size=512)
        movement=steps[p].cumsum(2)
        y=pos+movement[:,:,-1:, :]
        truth=sheet[idx[:,None,None],y[...,0],y[...,1]]
        loc=y[:,:,None]-np.concatenate([np.zeros((512,4,1,2),int),movement],2)[:,:,:,None,:]
        visible=((loc>=4)&(loc<10)).all(-1)
        inv=np.full((14,14),36);inv[pos[:,0],pos[:,1]]=np.arange(36)
        src=inv[y[...,0],y[...,1]]
        return a,train,x,p,q,truth,src,visible.all(2)
    return pos,steps,[episode(s) for s in sheets(k)]
def run(k):
    pos,steps,E=env(k);main=Camera();fresh=Camera();logs=[];data=[];cost=[];state=[]
    for visit in range(2):
        main.train(*E[visit][:2])
        if visit:fresh.train(*E[visit][:2])
        state.append(main.maps())
        for a,v,x,p,q,y,src,stay in E:
            known=np.where(src<36,x[np.arange(512)[:,None,None],src.clip(0,35)],main.total.mean())
            pred=np.stack([main.predict(x,p),main.predict(x,p[:,:,:1]),main.predict(x,p[:,:,::-1]),main.predict(x,(p+1)%4),main.table(x,p),known,fresh.predict(x,p)],1)
            logs.append(pred)
            iy=np.arange(512);pay=y[iy,:,q]
            pick=pred[iy,:,:,q].argmax(2)
            regret=pay.max(1)[:,None]-np.take_along_axis(pay,pick,1)
            for z,mask in enumerate([None,stay,(src!=36)&~stay]):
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
    np.save(here/f'raw{k}.npy',logs);np.save(here/f'state{k}.npy',state)
    cost=np.array(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([793,1]).integers(0,12,(50000,12))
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
