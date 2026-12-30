from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.v1 import Network, Unit
worlds=['motion','sound','diffusion']
def generate(seed):
    rng=np.random.default_rng(seed)
    n=4096
    seen=np.repeat(rng.random(n//4)>=.25,4);seen[:1024]=True
    speed=np.repeat(rng.choice([-.22,-.1,.1,.22],size=n//64),64)
    pos=(rng.uniform(0,8)+speed.cumsum())%8
    dist=(np.arange(8)-pos[:,None]+4)%8-4
    motion=np.exp(-.5*(dist/.8)**2)
    period=np.repeat(rng.choice([12,20,32],size=n//128),128)
    phase=rng.uniform(0,2*np.pi)+np.cumsum(np.repeat(2*np.pi/(period*8),8))
    sound=((np.sin(phase)+.25*np.sin(2*phase))/1.25).reshape(n,8)
    diff=rng.normal(0,.06,(n,8));ix=np.flatnonzero(rng.random(n)<.2)
    diff[ix,rng.integers(8,size=len(ix))]+=rng.choice([-.6,.6],size=len(ix))
    A=.65*np.eye(8)+.15*(np.roll(np.eye(8),1,0)+np.roll(np.eye(8),-1,0))
    diff[0]=diff[0].clip(-1,1)
    for i in range(1,n):diff[i]=(diff[i]+A@diff[i-1]).clip(-1,1)
    data=np.stack([motion,sound,diff])
    return (data+rng.normal(0,.025,data.shape)).clip(-1,1),seen
def check():
    rng=np.random.default_rng(1)
    x=rng.normal(size=(60,2,8));seen=rng.random((60,2))>.4
    m=Unit(2,8);X=[]
    for v,b in zip(x,seen):
        m.step(v,v,b);X.append(m.features)
    for i in range(2):
        F=np.array(X)[:-1,i][seen[1:,i]];Y=x[1:,i][seen[1:,i]]
        assert np.allclose(np.linalg.solve(np.eye(17)+F.T@F,F.T@Y),m.weights[i])
    for mode in ['connected','parallel','equal','fast']:
        a=Network(2,8,mode);b=Network(2,8,mode)
        for v,mask in zip(x,seen):
            a.observe(v,mask);b.observe(np.where(mask[:,None],v,np.nan),mask)
            assert np.array_equal(a.predict()[0],b.predict()[0])
def run():
    check()
    seeds=range(29600,29620)
    streams,masks=zip(*(generate(s) for s in seeds))
    X=np.concatenate(streams);mask=np.repeat(np.array(masks),3,axis=0)
    n,t,c=X.shape
    age=np.zeros_like(mask,int)
    for i in range(1,t):age[:,i]=np.where(mask[:,i],0,age[:,i-1]+1)
    rows=[]
    for j in range(n):
        if j%3==0:rows.append(dict(seed=29600+j//3))
        indices=np.flatnonzero(age[j]==1)[:2]
        use=np.r_[indices[0]-1,indices[0]+np.arange(4),indices[1]]
        rows[-1][worlds[j%3]]=dict(indices=use,actual=X[j,use],before=X[j,use-1],age=age[j,use],hidden=int((~mask[j]).sum()),models={})
    for k in ['hold','fast','connected','parallel','equal']:
        net=Network(n,c,k) if k!='hold' else None
        hold=np.zeros((n,c));pred=np.empty_like(X);low=np.empty_like(X);high=np.empty_like(X);wt=np.empty_like(X)
        for i in range(t):
            if net:
                pred[:,i],low[:,i],high[:,i],wt[:,i]=net.predict()
                net.observe(np.where(mask[:,i,None],X[:,i],np.nan),mask[:,i])
            else:
                pred[:,i]=hold
                hold[mask[:,i]]=X[mask[:,i],i]
        assert np.isfinite(pred).all()
        err=((pred-X)**2).mean(2)
        for j in range(n):
            r=rows[j//3][worlds[j%3]];ix=r['indices'];a=age[j]
            m=dict(pred=pred[j,ix],missing=err[j,a>0].mean(),visible=err[j,mask[j]&(np.arange(t)>=1024)].mean(),early=err[j,(a>0)&(a<=4)].mean(),late=err[j,a>4].mean())
            if k not in ['hold','fast']:
                m.update(fast=low[j,ix],slow=high[j,ix],weight=wt[j,ix],block=((high[j,1024::4]-X[j,1024:].reshape(-1,4,c).mean(1))**2).mean())
            r['models'][k]=m
    for row in rows:
        for w in worlds:
            m=row[w]['models'];u=m['connected']
            row[w]['learn']=u['missing']<=.9*m['hold']['missing']
            for k in ['fast','parallel','equal']:
                row[w][k]=u['missing']<=.95*m[k]['missing'] and u['visible']<=1.05*m[k]['visible']
    return rows
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps(run(),default=lambda x:x.tolist(),allow_nan=False))
