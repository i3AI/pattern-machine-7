from pathlib import Path
import sys,json,numpy as np,runpy
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.v1 import Network
from pm7.transfer_v1 import advance
from pm7.memory_v1 import Episodes,LinearFuture
prev=runpy.run_path(str(here.parent/'296/run.py'))
generate=prev['generate'];worlds=prev['worlds']
def privileged(seed,observed):
    rng=np.random.default_rng(seed);n=4096
    rng.random(n//4);rates=[-.22,-.1,.1,.22]
    speed=np.repeat(rng.choice(rates,size=n//64),64)
    pos=(rng.uniform(0,8)+speed.cumsum())%8
    def spot(p):
        d=(np.arange(8)-p[...,None]+4)%8-4
        return np.exp(-.5*(d/.8)**2)
    periods=[12,20,32];period=np.repeat(rng.choice(periods,size=n//128),128)
    phase=rng.uniform(0,2*np.pi)+np.cumsum(np.repeat(2*np.pi/(period*8),8))
    def sound(p):return ((np.sin(p)+.25*np.sin(2*p))/1.25).reshape(-1,8)
    diff=rng.normal(0,.06,(n,8));ix=np.flatnonzero(rng.random(n)<.2)
    diff[ix,rng.integers(8,size=len(ix))]+=rng.choice([-.6,.6],size=len(ix))
    A=.65*np.eye(8)+.15*(np.roll(np.eye(8),1,0)+np.roll(np.eye(8),-1,0))
    diff[0]=diff[0].clip(-1,1)
    for i in range(1,n):diff[i]=(diff[i]+A@diff[i-1]).clip(-1,1)
    data=np.stack([spot(pos),sound(phase),diff])
    assert np.array_equal((data+rng.normal(0,.025,data.shape)).clip(-1,1),observed)
    op=np.mean([np.linalg.matrix_power(A,j) for j in range(9,17)],0)
    out=[]
    for t in range(128,n,16):
        m=np.mean([spot(pos[t-1]+s*np.arange(9,17)) for s in (rates if t%64==0 else [speed[t-1]])],axis=(0,1))
        v=np.mean([sound(phase[t*8-1]+np.arange(65,129)*2*np.pi/(8*p)) for p in (periods if t%128==0 else [period[t-1]])],axis=(0,1))
        out.append([m,v,diff[t-1]@op])
    return np.array(out).transpose(1,0,2)
def run():
    seeds=range(29800,29820);n=len(seeds)*3
    streams,mask=zip(*(generate(s) for s in seeds));X=np.concatenate(streams);m=np.repeat(mask,3,axis=0)
    nets=[Network(n,8,k) for k in ['connected','parallel']]
    for t in range(4096):
        for net in nets:net.observe(np.where(m[:,t,None],X[:,t],np.nan),m[:,t])
    def collect(offset,stride):
        raw=[generate(s+offset)[0] for s in seeds];data=np.concatenate(raw)
        rows=[];Y=[]
        for t in range(4096):
            if 128<=t<=4080 and t%stride==0:
                f=nets[0].fast.forecast;h=nets[0].slow.forecast
                rows.append(dict(first=f,together=np.hstack([f,h]),parallel=np.hstack([nets[1].fast.forecast,nets[1].slow.forecast]),history=data[:,t-8:t].reshape(n,-1)))
                Y.append(data[:,t+8:t+16].mean(1))
            for net in nets:advance(net,data[:,t])
        return {k:np.stack([r[k] for r in rows],1) for k in rows[0]},np.stack(Y,1),raw
    A,Y,_=collect(100000,4);B,Z,raw=collect(200000,16)
    assert Y.shape==(n,989,8) and Z.shape==(n,248,8)
    oracle=np.concatenate([privileged(s+200000,r) for s,r in zip(seeds,raw)])
    result=[]
    for j in range(n):
        seed=seeds[j//3];w=j%3
        if w==0:result.append(dict(seed=seed))
        forecasts={'constant':np.broadcast_to(Y[j].mean(0),Z[j].shape),'privileged':oracle[j]}
        for k in A:
            x=A[k][j];q=B[k][j];mem=Episodes(1024,x.shape[1],8)
            for a,v in zip(x,Y[j]):mem.add(a,v)
            forecasts[k+'Memory']=mem.predict(q)
            assert np.allclose(forecasts[k+'Memory'][0],Y[j,np.argsort(((x-q[0])**2).sum(1))[:16]].mean(0))
            forecasts[k+'Linear']=LinearFuture(x,Y[j]).predict(q)
        u=np.random.default_rng([seed,w,297]).normal(size=8);u/=np.linalg.norm(u)
        models={}
        for k,v in forecasts.items():
            err=v-Z[j];models[k]=dict(vector=(err**2).mean(),answer=((err@u)**2).mean(),pred=v[:6],output=v[:6]@u)
        for k,d in models.items():
            d['sens']=d['vector']/models['constant']['vector']
            d['task']=d['answer']/models['constant']['answer']
            d['transfer']=max(d['sens'],d['task'])<=.8
        result[-1][worlds[w]]=dict(models=models,inputs={k:b[j,:6] for k,b in B.items()},truth=Z[j,:6],answer=Z[j,:6]@u,query=u,predictable=models['privileged']['sens']<.8)
    return result
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps(run(),default=lambda x:x.tolist(),allow_nan=False))
