"""Recursive sensory forecasting. Each row represents an independent learning stream."""
import json
from pathlib import Path
import numpy as np

bits=np.array([[int(c) for c in f'{i:04b}'] for i in range(16)])
held=[0,15,5,10]
seen=np.setdiff1d(np.arange(16),held)
points=[256,1024,4096,8192]

def clips(rng,n=None):
    if n:
        start=rng.integers(12,size=n)
        direction=rng.choice([-1,1],n)
        bg=rng.choice(seen,(n,6))
    else:
        start,d,a,b=np.indices((12,2,4,4)).reshape(4,-1)
        direction=2*d-1
        bg=np.array(held)[np.stack([a,b,(a+b)%4,(a+2*b)%4,(2*a+b)%4,(a-b)%4],1)]
    pos=(start[:,None]+direction[:,None]*np.arange(6))%12
    return np.concatenate([np.eye(12)[pos],bits[bg]],2)

def net(rng,d,w):
    return [rng.normal(0,np.sqrt(2/d),(d,w)),np.zeros(w),rng.normal(0,1/np.sqrt(w),(w,16)),np.zeros(16)]

def predict(p,x):
    h=np.maximum(x@p[0]+p[1],0)
    return h,1/(1+np.exp(-np.clip(h@p[2]+p[3],-60,60)))

examples=[0,16,37,74]
def train(p,x,y,test,actual,stops):
    m,v=[[np.zeros_like(z) for z in p] for _ in range(2)]
    history=[]
    for i in range(0,len(x),16):
        batch=x[i:i+16]
        h,out=predict(p,batch)
        de=(out-y[i:i+16])/out.size
        dh=(de@p[2].T)*(h>0)
        step=i//16+1
        for j,g in enumerate([batch.T@dh,dh.sum(0),h.T@de,de.sum(0)]):
            m[j]=.9*m[j]+.1*g
            v[j]=.999*v[j]+.001*g*g
            p[j]-=.01*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
        if i+16 in stops:
            o=predict(p,test)[1]
            history.append(dict(n=i+16,acc=(o[:,:12].argmax(1)==actual[:,:12].argmax(1)).mean(),
                                error=np.abs(o[:,:12]-actual[:,:12]).mean(),output=o[examples].tolist()))
    return history

def pair(c,t):
    return c[:,t:t+2].reshape(len(c),32)

def run(seed):
    rng=np.random.default_rng(seed)
    src,c,test=clips(rng,4096),clips(rng,8192),clips(rng)
    p=net(rng,32,32)
    lower=train(p,pair(src,0),src[:,2],pair(test,0),test[:,2],[4096])[0]
    def features(z):
        a,b,target=[(predict(p,pair(z,t))[1]>=.5).astype(float) for t in [0,1,3]]
        ideal=pair(z,2).copy()
        ideal[:,12:16]=ideal[:,28:]=0
        full=z[:,:3].reshape(len(z),48)
        return dict(recursive=np.hstack([a,b]),single=np.hstack([np.zeros_like(b),b]),
                    ideal=ideal,direct=pair(z,1),full=full,wide=full),target
    x,y=features(c)
    tx,ty=features(test)
    base=net(rng,32,32)
    history={}
    for name,featureset in x.items():
        model=[v.copy() for v in base] if featureset.shape[1]==32 else net(rng,48,44 if name=='wide' else 32)
        history[name]=train(model,featureset,y if name in ['recursive','single'] else c[:,5],tx[name],test[:,5],points)
    return dict(seed=seed,lower=lower,history=history,clips=test[examples].astype(int).tolist(),
                inputs={k:v[examples].astype(int).tolist() for k,v in tx.items()},target=ty[examples].astype(int).tolist(),
                exact=(ty[:,:12]==test[:,5,:12]).all(1).mean())
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(s) for s in range(200,220)],indent=2)+'\n')
