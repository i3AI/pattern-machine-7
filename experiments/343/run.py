import sys,json,numpy as np,runpy
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.feedback_v2 import messages
from pm7.coordinate_v1 import compress,overlap
phase=runpy.run_path(str(here.parent/'340/run.py'))
wave=runpy.run_path(str(here.parent/'342/run.py'))

def data(seed):
    a,_,push,_=phase['data'](seed)
    a=phase['rotate'](a,seed)
    rng=np.random.default_rng(seed+100000)
    drive=rng.normal(size=(21504,2))
    for i in range(1,len(drive)):
        rho=.965 if i<17408 else .8
        drive[i]=rho*drive[i-1]+np.sqrt(1-rho**2)*drive[i]
    z=wave['simulate'](drive)[1024:]
    b=(z[:,:4].reshape(-1,8)+rng.normal(0,.025,(len(z),8)))@np.linalg.qr(rng.normal(size=(8,8)))[0]
    raw=np.stack([a,b],1)
    common=np.column_stack([messages(f)[1] for f in (a,b)])
    now=raw.reshape(len(raw),2,2,4).transpose(2,0,1,3).reshape(2,len(raw),8)
    X=np.zeros((2,len(raw),68))
    for i in range(2):
        X[i,:,:4]=common
        X[i,7:,4:]=np.lib.stride_tricks.sliding_window_view(now[i],8,axis=0).swapaxes(1,2).reshape(-1,64)
    meter=np.column_stack((push,z[:,4]))+np.random.default_rng([seed,343]).normal(0,.05,(len(z),4))
    return X,now,meter
def run(seed):
    X,now,Y=data(seed)
    test=np.array([1,4,8,16])
    learned=np.setdiff1d(np.arange(1,17),test)
    assert len(learned)==12 and not np.intersect1d(learned,test).size
    rng=np.random.default_rng([seed,343,1])
    periods=[];examples=[]
    for start,end in [(8192,16368),(16384,20458)]:
        errors=[];counts=[];corr=[];cases=[]
        for t in range(start,end,512):
            tr=np.arange(t-22-4096,t-22)
            ix=np.arange(t,min(t+512,end))
            assert tr[-1]+16+6<t and ix[-1]+22<len(Y)
            x=X[:,tr];center=x.mean(1,keepdims=True)
            y=Y[tr[:,None]+learned].reshape(len(tr),-1)
            loc=now[:,tr+1]
            codes=compress(x-center,X[:,ix]-center,y-y.mean(0),loc-loc.mean(1,keepdims=True),rng,seed%2,t==8192)
            target=Y[tr[:,None]+test].reshape(len(tr),-1)
            offset=target.mean(0)
            actual=Y[ix[:,None]+test].reshape(len(ix),4,2,2)
            p=[];o=[]
            for k,(a,b) in enumerate(codes):
                w=np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T@(target-offset))
                p.append((b@w+offset).reshape(len(ix),4,2,2))
                if k<4:o.append(overlap(b))
            p=np.stack(p,1)
            loss=((p-actual[:,None])**2).sum(-1)
            errors.append(loss.sum(0));counts.append(len(ix));corr.append(o)
            def record(j):
                return dict(t=ix[j],input=X[:,ix[j]],code=[b[j] for a,b in codes],actual=actual[j],forecast=p[j],loss=loss[j])
            val=loss.mean((2,3))
            for j in [0,val[:,0].argmax(),(val[:,1]-val[:,0]).argmax()]:cases.append(record(j))
        periods.append(dict(error=np.sum(errors,0)/sum(counts),overlap=np.average(corr,0,weights=counts),n=sum(counts)))
        examples.extend([cases[0],max(cases,key=lambda e:e['loss'][0].mean()),max(cases,key=lambda e:(e['loss'][1]-e['loss'][0]).mean())])
    d=np.array([p['error'] for p in periods]).mean(2)
    c=np.mean([p['overlap'] for p in periods],0)
    avg=d.mean((0,2))
    gates=[(d[:,0]<=1.25*d[:,5]+.005).all(),(d[:,0]<=1.15*d[:,4]+.005).all(),avg[0]<=.90*avg[1],avg[0]<=.90*avg[2],c[0]+.15<=c[1]]
    return dict(seed=seed,periods=periods,examples=examples,gates=gates,passes=all(gates),local=bool(avg[0]<=.9*avg[3]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(34300,34320)],default=lambda x:x.tolist(),allow_nan=False))
