from pathlib import Path
import sys,json,numpy as np,copy,runpy
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.plasticity_v1 import Queue,Compose,assignments
base=runpy.run_path(str(here.parent/'336/run.py'))
def run(seed):
    x,pair,E,a,G,U,lag=base['data'](seed)
    detected,revised,ready=assignments(x,True)
    if seed==33700:
        assert np.array_equal(detected,base['assignments'](x))
        y=x.copy();y[:,49152:]*=-1
        d,r,_=assignments(y)
        assert np.array_equal(detected[:49152],d[:49152]) and np.array_equal(revised[:49136],r[:49136])
    Q=np.linalg.qr(np.random.default_rng([seed,330]).normal(size=(2,8,6)))[0]
    models=[Compose(Q,'shared'),Compose(Q,'shared'),Queue(Q),Queue(Q),Compose(Q,'shared'),Compose(Q,'whole')]
    labels=[detected]*6
    updates=[detected,revised,detected,revised,pair,detected]
    seen=np.zeros((6,4),int)
    steps=np.zeros((6,4),int)
    saved=[];stats=[];frozen=[]
    visits=[(j*4096+2032,j*4096+4080) for j in range(9,12)]+[(49152,49216),(55280,57328)]+[(57344+j*2048,57408+j*2048) for j in range(3)]
    def evaluate(nets,ix):
        entries=[m.read(x[:,ix],label[ix]) for m,label in zip(nets,labels)]
        z,s,p=[np.stack(v) for v in zip(*entries)]
        choice=np.where((p*U[ix]).sum(-1)>=0,1,-1)
        val=(U[ix]*E[ix]).sum(1)
        loss=abs(val)-val*choice
        err=((s-x[:,ix+1])**2).mean((1,3))
        def record(j):
            t=ix[j]
            return dict(t=t,x=x[:,t],pair=pair[t],label=detected[t],truth=E[t],actual=x[:,t+1],goal=U[t],pred=p[:,j],msg=z[:,:,j],near=s[:,:,j],choice=choice[:,j],loss=loss[:,j])
        return np.stack((loss,err),2),record
    pre=0
    for t in range(0,len(pair),64):
        for k,(m,label) in enumerate(zip(models,updates)):
            m.prepare()
            if t>=128:
                ix=np.arange(t-80,t-16)
                assert ix[-1]+16<t
                y=(a[ix,None,None]*G[ix[:,None]+np.arange(1,17)]).reshape(-1,32)
                seen[k]+=np.bincount(label[ix],minlength=4)
                m.update(x[:,ix],label[ix],x[:,ix+1],y)
                if isinstance(m,Queue):
                    steps[k]=m.count
                    assert np.array_equal(seen[k],m.count*64+np.array([len(a) for a in m.pending]))
                else:steps[k,np.unique(label[ix])]+=1
        if t==0:
            preds=[m.read(x[:,:64],detected[:64])[2] for m in models]
            assert all(np.array_equal(preds[0],p) for p in preds)
        if t==49152:
            pre=steps[:,3].copy()
            assert seen[4,3]==0 and seen[4].sum()==49152-64
            assert models[1].b[0].t>0
            frozen,record=evaluate(copy.deepcopy(models),np.arange(t,t+2048))
            saved+=[record(0),record(frozen[0,:,0].argmax()),record((frozen[2,:,0]-frozen[0,:,0]).argmax())]
        ix=np.arange(t,t+64)
        if any(t<b and t+64>start for start,b in visits):
            v,record=evaluate(models,ix)
            if t==49152:assert np.allclose(v,frozen[:,:64])
            stats.append((ix,v))
            if t in [38912,43008,47104,55360,57344,59392,61440]:saved.append(record(0))
        for m,label in zip(models,labels):m.observe(x[:,ix],label[ix])
    ids=np.concatenate([i for i,v in stats])
    values=np.concatenate([v for i,v in stats],1)
    windows=np.stack([values[:,(ids>=lo)&(ids<hi)].mean(1) for lo,hi in visits])
    fr=frozen.mean(1)
    loss=windows[:,:,0]
    gates=np.stack([fr[:,0]<=.12,fr[:,0]<=.5*fr[5,0],loss[3]<=.20,loss[4]<=.12,loss[:3].max(0)<=.20,loss[5:].max(0)<=.20,fr[:,1]<=1.1*fr[4,1]+.005],1)
    pending=[[len(p) for p in m.pending] for m in models[2:4]]
    return dict(seed=seed,lag=lag,pre=pre,false=[int((d[48:49136]==3).sum()) for d in (detected,revised)],ready=ready,
        wrong=[int((d[48:49136]!=pair[48:49136]).sum()) for d in (detected,revised)],pending=pending,
        windows=windows,frozen=fr,passes=gates.all(1),gates=gates,review=bool(fr[1,0]+.05<=fr[0,0]),both=bool(fr[3,0]+.05<=fr[2,0]),examples=saved)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(33700,33720)],default=lambda x:x.tolist(),allow_nan=False))
