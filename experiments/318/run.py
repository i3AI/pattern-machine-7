from pathlib import Path
import numpy as np,sys,json
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.probation_v1 import Probation,Consolidate,ridge
from pm7.spatial_v1 import neighbors,history
truth=.98*np.array([[1,0,0],[0,0,1],[0,1,0],[0,-1,0]])
def field(rng,n):
    total=200 if n==24 else 30
    seq=np.stack([np.roll(np.repeat(rng.permutation(3),n//3),rng.integers(n)) for _ in range(total)])
    rare=np.arange(40,160,3) if n==24 else np.arange(0,30,3)
    seq[rare,rng.integers(n,size=len(rare))]=3
    lengths=rng.integers(20,53,total)
    ev=np.repeat(np.arange(total),lengths)
    age=np.arange(len(ev))-np.repeat(np.cumsum(lengths)-lengths,lengths)
    z=np.empty((len(ev)+1,n));z[0]=rng.normal(0,.5,n)
    noise=rng.normal(0,.5*np.sqrt(1-.98**2),ev.shape+(n,))
    l=seq[ev]
    for t,r in enumerate(l):
        z[t+1]=.98*np.choose(r,[np.roll(z[t],1),np.roll(z[t],-1),z[t],-z[t]])+noise[t]
    assert np.array_equal(np.flatnonzero((seq==3).any(1)),rare) and (l==3).sum(1).max()==1
    return z,l,ev,age

def run(seed):
    rng=np.random.default_rng(seed)
    nets=[Probation(),Consolidate('validate'),Probation(True)]
    row=dict(seed=seed,windows={},examples=[],states=[],admissions=[[],[],[]])
    gram=np.tile(.05*np.eye(3),(4,1,1));cross=np.zeros((4,3,1))
    for n in (24,72):
        z,l,ev,age=field(rng,n)
        x=neighbors(z[:-1]);y=z[1:];h=history(x);v=history(y[:,:,None])
        pred=np.empty((len(y),5,n))
        pred[:,3]=(x[:,:,None]@ridge(h,v))[:,:,0,0]
        for net in (nets[0],nets[2]):net.clear()
        for a in range(0,len(y),12):
            b=min(a+12,len(y));sl=slice(a,b)
            if a==24:
                assert np.array_equal(h[a],x[a-4:a].transpose(1,0,2))
                assert np.array_equal(v[a,:,:,0],y[a-4:a].T)
            for m,net in enumerate(nets):
                pred[sl,m]=net.predict(x[sl],h[sl],v[sl])
            pred[sl,4]=(x[sl]*np.linalg.solve(gram,cross)[:,:,0][l[sl]]).sum(2)
            if a==0:pred[0,:4]=z[0]
            if b-a!=12:continue
            for m,net in enumerate(nets):
                if m==1:
                    pick=net.block(x[sl],y[sl])
                    log=dict(source='space',site=pick) if pick>=0 else None
                else:log=net.update_block(x[sl],y[sl])
                if log:
                    log.update(width=n,tick=b,weights=net.bank.maps()[-1,:,0])
                    row['admissions'][m].append(log)
            for k in range(4):
                mask=l[sl]==k
                X=x[sl][mask];Y=y[sl][mask]
                gram[k]+=X.T@X;cross[k]+=X.T@Y[:,None]
        weights=[net.bank.maps()[:,:,0] for net in nets]
        dist=[np.linalg.norm(w[:,None]-truth[None],axis=2).min(0) for w in weights]
        row['states'].append(dict(weights=weights,dist=dist))
        loss=((pred-y[:,None])**2).transpose(0,2,1)
        masks=dict(rare=(l==3)&(ev[:,None]>=100),common=(l!=3)&(ev[:,None]>=160)) if n==24 else dict(wideRare=l==3,wideCommon=l!=3)
        for key,mask in masks.items():
            early=mask&(age[:,None]<4);late=mask&~early
            if key in ['rare','wideRare']:assert early.sum()==(80 if n==24 else 40)
            row['windows'][key]=dict(early=loss[early].mean(0),late=loss[late].mean(0),full=loss[mask].mean(0))
            t,j=np.argwhere(mask&(age[:,None]==5))[0]
            row['examples'].append(dict(tick=t+1,x=z[t],target=y[t],pred=pred[t],site=j,rule=l[t]))
    r,c,wr,wc=[a['late'] for a in row['windows'].values()]
    row['quality']=all(a[0]<=min(1.5*a[4]+.002,.5*a[1]) for a in [r,wr])
    row['retained']=all(a[0]<=1.2*a[1]+.002 for a in [c,wc])
    row['discovery']=all(max(a['dist'][0])<=.2 for a in row['states'])
    row['delay']=all(a[0]<=.8*a[2] for a in [r,wr])
    row['passes']=row['quality'] and row['retained'] and row['discovery']
    return row
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(s) for s in range(31800,31820)],default=lambda x:x.tolist(),allow_nan=False))
