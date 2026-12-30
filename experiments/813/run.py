import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r813.unit import *
def views(images):
    def parts(im):
        z=im.reshape(-1,2,7,2,7).transpose(0,1,3,2,4).reshape(-1,4,7,7)
        u=np.concatenate([z[:,:2,3:],z[:,2:,:4]],1)
        return np.concatenate([u[:,:,:,:3],np.ones(u.shape[:3]+(1,))],3),u[:,:,:,3:]
    mask=np.zeros((14,14),bool);mask[3:7,3:11]=True;mask[10:,3:11]=True
    return *parts(images*(~mask)),*parts(images.transpose(0,2,1)),mask
def digits(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    assert len(np.unique(d['indices']))==12*3072
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,14,14)[k]/255
def run(k):
    I=digits(k);X,Y,U,V,mask=views(I)
    r=np.random.default_rng([813,k]);t=r.integers(4,size=len(I));s=(t+r.integers(1,4,size=len(I)))%4
    j=np.arange(len(I));q=U[j,t];T=V[j,t]
    model=Joint();direct=Ridge(132);full=Ridge(260);out=[]
    for i in j:
        if i and i%128==0:
            model.refit(i);direct.fit();full.fit()
        x,y=X[i],Y[i];a,c=U[i,s[i]],V[i,s[i]]
        z=halves(np.vstack([x,a[None]]),np.vstack([y,c[None]]))
        O=model.step(z,s[i],a,c,t[i],q[i])
        pick=O[:,:,0].argmax(1)
        obs=np.zeros((4,2,4,4));obs[s[i]]=[a,c]
        F=features(x,y,q[i],obs)
        out.append(np.concatenate([O,np.stack([q[i,:,2:3].repeat(4,1),features(x,y,q[i])@direct.W[t[i]],F@full.W[t[i]]])]))
        model.add(z,s[i],t[i],q[i,pick,None],T[i,pick,None])
        direct.add(s[i],features(x,y,a),c);full.add(t[i],F,T[i])
    P=np.stack(out)
    reg=T[:,:,0].max(1)[:,None]-np.take_along_axis(T[:,:,0],P[:,:,:,0].argmax(2),1)
    err=((P-T[:,None])**2).mean((2,3))
    data=[];cost=[]
    def ex(i):
        return dict(i=i,t=t[i],source=[s[i],-1,-1,-1,-1,s[i]],x=X[i],y=Y[i],a=U[i],b=V[i],q=q[i],truth=T[i],pred=P[i],image=I[i])
    for h in [-1,0,1,2,3]:
        select=(j>=2048)&((h<0)|(t==h))
        z=np.flatnonzero(select)
        for H in [reg,err]:
            data.append([ex(z[0]),ex(z[H[select][:,0].argmax()])]);cost.append(H[select].mean(0))
    np.save(here/f'out{k}.npy',P)
    cost=np.stack(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([813,1]).integers(0,12,(50000,12))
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
