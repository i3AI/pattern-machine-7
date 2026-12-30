from pathlib import Path
import numpy as np,sys,json,runpy
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.uncertainty_v1 import Correction
base=runpy.run_path(str(here.parent/'322/run.py'))
def run():
    seeds=range(32300,32320)
    z=np.concatenate([base['data'](s) for s in seeds])
    f=base['process'](z)
    n,T=f.shape[:2]
    origins=np.arange(0,4092,4)
    assert len(origins)==T
    idx=[];noise=[]
    for s in seeds:
        rng=np.random.default_rng([s,323,1])
        idx.append(rng.integers(8,size=T));noise.append(rng.normal(0,.05,T))
    j=np.repeat(idx,3,axis=0);noise=np.repeat(noise,3,axis=0)
    prior=f[:,:,[4,6]]
    z2=z[:1,:521].copy();z2[:,513:]*=-1
    assert np.allclose(f[:1,:129],base['process'](z2)[:,:129])
    corr=Correction(n*2);pred=[];loss=[]
    for t,b in enumerate(origins):
        q=np.repeat(j[:,t],2)
        a=np.repeat(z[:,b+4],2,axis=0)
        r=a[np.arange(len(a)),q]+np.repeat(noise[:,t],2)
        p=prior[:,t].reshape(-1,8)
        out=corr.predict(p,q,r)
        if t==128:
            altered=-a.copy();altered[np.arange(len(a)),q]=a[np.arange(len(a)),q]
            assert np.array_equal(out,corr.predict(p,q,altered[np.arange(len(a)),q]+np.repeat(noise[:,t],2)))
        e=(out-a[:,None])**2
        e[np.arange(len(a)),:,q]=0
        loss.append(e.sum(2).reshape(n,2,5)/7)
        pred.append(out.reshape(n,2,5,8))
        audit=t in [10,128,600,1000]
        if audit:
            L=corr.factor.L
            M=.98*L@L.transpose(0,2,1)+.02*(a-p)[:,:,None]*(a-p)[:,None]
        corr.learn(p,a)
        if audit:
            d,u=np.linalg.eigh(M)
            W=u[:,:,-2:]*np.sqrt(d[:,None,-2:])
            L=corr.factor.L
            assert np.allclose(L@L.transpose(0,2,1),W@W.transpose(0,2,1))
            eye=np.eye(8)
            approx=L@L.transpose(0,2,1)+eye*(corr.factor.diag-(L*L).sum(2))[:,:,None]
            assert np.linalg.eigvalsh(approx).min()>-1e-10
            assert np.allclose(approx.diagonal(axis1=1,axis2=2),corr.full.diagonal(axis1=1,axis2=2))
    loss=np.stack(loss,1);pred=np.stack(pred,1)
    rows=[]
    for i,s in enumerate(np.repeat(seeds,3)):
        if i%3==0:rows.append(dict(seed=s))
        windows=[];examples=[]
        for v in range(4):
            lo,hi=(513,1024) if v<3 else (5,256)
            ix=np.flatnonzero((origins+5>=v*1024+lo)&(origins+5<=v*1024+hi))
            windows.append(loss[i,ix].mean(0))
            gap=loss[i,ix,0,3]-loss[i,ix,0,0]
            for t in [ix[0],ix[gap.argmax()],ix[gap.argmin()]]:
                b=origins[t]
                examples.append(dict(tick=b+1,x=z[i,b],previous=z[i,b-1],message=f[i,t,0],priorMessage=f[i,t-1,0],j=j[i,t],reading=z[i,b+4,j[i,t]]+noise[i,t],pred=pred[i,t],actual=z[i,b+4],loss=loss[i,t]))
        avg=np.mean(windows,0)
        tests={}
        for m,k in enumerate(['upper','flat']):
            a=avg[m]
            tests[k]=dict(passes=a[0]<=min(.9*a[3],1.1*a[1]+.0005,.9*a[4]) and windows[3][m,0]<=1.05*windows[3][m,3],signal=a[0]<=.9*a[2])
        rows[-1][base['base']['worlds'][i%3]]=dict(windows=windows,examples=examples,tests=tests)
    return rows
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps(run(),default=lambda x:x.tolist(),allow_nan=False))
