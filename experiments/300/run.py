from pathlib import Path
import numpy as np,runpy,sys,json
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.feedback_v1 import Bank,Feedback,Unit
base=runpy.run_path(str(here.parent/'296/run.py'))
def run():
    seeds=range(30000,30020);worlds=base['worlds'];n=60
    def get(off):
        s,m=zip(*(base['generate'](v+off) for v in seeds))
        return np.concatenate(s),np.repeat(m,3,axis=0)
    X,_=get(0);Y,_=get(100000);Z,visible=get(200000)
    banks=[Bank(x,y) for x,y in zip(X,Y)]
    trained=Unit(n,8)
    for data in (X,Y):
        for v in data.transpose(1,0,2):trained.step(v,v,np.ones(n,bool))
    net=Feedback(banks,trained)
    for bank,y in zip(banks,Y):
        f,s=bank.pair.encode(y,np.array([128]))
        k=bank.retrieve(np.tile(y[108:128],(5,1,1)))
        for i,key,q in [(0,'slow',s),(3,'local',f),(4,'long',y[109:128].reshape(1,-1))]:
            assert np.allclose(k[i].ravel(),bank.banks[key].predict(q)[0])
    check=Unit(1,8)
    for key in ['inv','weights','last','features','forecast']:setattr(check,key,getattr(trained,key)[:1].copy())
    replica=Feedback(banks[:1],check)
    scores=np.empty((n,4096,7));rawloss=np.empty((n,4096,6))
    age=np.zeros_like(visible,int);hold=np.zeros((n,8));records=[[] for j in range(n)]
    for i in range(4096):
        seen=visible[:,i];v=Z[:,i]
        age[:,i]=np.where(seen,0,age[:,i-1]+1)
        out,f,c,w=net.step(np.where(seen[:,None],v,np.nan),seen)
        duplicate=replica.step(np.where(seen[:1,None],v[:1],12345),seen[:1])[0]
        assert np.allclose(out[0],duplicate[0],atol=1e-10)
        pred=np.concatenate((out,hold[:,None]),axis=1)
        scores[:,i]=((pred-v[:,None])**2).mean(-1)
        rawloss[:,i]=((f-v[:,None])**2).mean(-1)
        hold[seen]=v[seen]
        for j in np.flatnonzero((age[:,i]>0)&(age[:,i]<=8)):
            if len(records[j])<4 or (age[j,i]>4 and len(records[j])<8):
                records[j].append(dict(tick=i,age=age[j,i],pred=pred[j],fast=f[j],context=c[j],weight=w[j],target=v[j],before=net.buffer[j,0,-2].copy()))
    rows=[]
    for j in range(n):
        if j%3==0:rows.append(dict(seed=seeds[j//3]))
        a=age[j];D={}
        for i,k in enumerate([*net.methods,'last']):
            s=scores[j,:,i]
            D[k]=dict(missing=s[a>0].mean(),visible=s[visible[j]&(np.arange(4096)>=1024)].mean(),early=s[(a>0)&(a<=4)].mean(),late=s[a>4].mean(),internal=rawloss[j,a>0,i].mean() if i<6 else None)
        def passes(k):return D['slow']['missing']<=.95*D[k]['missing'] and D['slow']['visible']<=1.05*D[k]['visible']
        rows[-1][worlds[j%3]]=dict(models=D,examples=records[j],use=passes('fast'),align=passes('mean'),scale=passes('local'),mix=passes('recall'),compact=D['slow']['missing']<=1.05*D['long']['missing'])
    return rows
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps(run(),default=lambda x:x.tolist(),allow_nan=False))
