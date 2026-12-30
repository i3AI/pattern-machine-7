"""Local representation transfer with an explicit distribution over positions."""
from pathlib import Path
import importlib.util,json
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('previous',here.parent/'034/run.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
def clips(rng,n=None):
    if n:
        pos=rng.integers(32,size=n)
        vel=rng.choice([-2,-1,1,2],n)
        hidden=rng.integers(2,size=n).astype(bool)
        levels=rng.choice([.6,1.],(n,2))
    else:
        pos,k,b,c,h=np.indices((32,4,2,2,2)).reshape(5,-1)
        vel=np.array([-2,-1,1,2])[k]
        hidden=h.astype(bool)
        levels=.75+.15*np.stack([b,c],1)
    frames=np.eye(32)[(pos[:,None]+vel[:,None]*[-1,0,1,2])%32]
    frames[:,:2]*=levels[:,:,None]
    frames[hidden,0]=0.
    target=np.eye(32)[(pos-2*vel)%32]
    actual=target.copy()
    actual[hidden]=np.eye(32)[(pos[hidden,None]+[-4,-2,2,4])%32].mean(1)
    return frames,target,actual,hidden

def predict(p,x):
    raw=m.patch(x,6)
    h,s=m.forward(p[:4],raw)
    code=m.patch(m.frames(s),6)
    a=np.maximum(code@p[4]+p[5],0)
    logits=(a@p[6]+p[7]).reshape(-1,32)
    q=np.exp(logits-logits.max(1,keepdims=True))
    return q/q.sum(1,keepdims=True),(raw,h,s,code,a)

def train(init,x,y,tune,z,truth,mask,demo,cal,labels):
    p=[v.copy() for v in init]
    mean,var=[[np.zeros_like(v) for v in p] for _ in range(2)]
    history=[]
    for step,i in enumerate(range(0,len(x),16),1):
        q,(raw,h,s,code,a)=predict(p,x[i:i+16])
        dx,g=m.backward(p[4:],code,a,(q-y[i:i+16]).reshape(-1,1)/16)
        if tune:_,f=m.backward(p[:4],raw,h,m.unpatch(dx)*s*(1-s))
        else:f=[None]*4
        for j,d in enumerate(f+g):
            if d is None:continue
            mean[j]=.9*mean[j]+.1*d
            var[j]=.999*var[j]+.001*d*d
            p[j]-=.01*(mean[j]/(1-.9**step))/(np.sqrt(var[j]/(1-.999**step))+1e-8)
        if i+16 in [256,1024]:
            q,cache=predict(p,z)
            tv=np.abs(q-truth).sum(1)/2
            assert np.allclose(q.sum(1),1)
            seen,hidden=q[::2],q[1::2]
            target=truth[::2].argmax(1)
            hit=(seen.argmax(1)==target).astype(float)
            blind=(hidden.argmax(1)==target).astype(float)
            qc=predict(p,cal)[0].argmax(1)
            correct=(qc==labels).astype(float)
            gain=float((correct[::2]-correct[1::2]).mean())
            policies={}
            for name in ['never','always','mask','reliable','confidence','gain','best']:
                cases=[]
                for covered in [False,True]:
                    for reliability in [.1,.9]:
                        base=blind if covered else hit
                        benefit=reliability*(hit-base)-.25
                        buy=dict(never=False,always=True,mask=covered,reliable=covered and reliability==.9,
                            confidence=covered and reliability*(1-hidden.max(1))>.25,
                            gain=covered and reliability*gain>.25,best=benefit.mean()>0)[name]
                        buy=np.broadcast_to(buy,len(hit))
                        value=base+buy*benefit
                        cases.append(dict(reward=value.mean(),rate=buy.mean(),decision=buy[demo[::2]//2].astype(int).tolist(),
                                          example=value[demo[::2]//2].tolist()))
                policies[name]=dict(cases=cases,reward=float(np.mean([case['reward'] for case in cases])))
            history.append(dict(gain=gain,policies=policies,n=i+16,error=tv.mean(),missing=tv[mask].mean(),seen=tv[~mask].mean(),
                acc=(q[~mask].argmax(1)==truth[~mask].argmax(1)).mean(),
                mass=(q[mask]*(truth[mask]>0)).sum(1).mean(),peak=q[mask].max(1).mean(),
                output=q[demo].tolist(),code=m.frames(cache[2])[demo].tolist()))
    return history
def run(seed):
    rng=np.random.default_rng(seed)
    a=clips(rng,2048)[0]
    b,y,_,_=clips(rng,1024)
    z,_,truth,mask=clips(rng)
    init=m.network(rng,2)+m.network(rng,2)
    decoder=m.network(rng,1)
    demo=np.array([0,1,330,331,564,565,990,991])
    start=rng.integers(32,size=128)
    velocity=rng.choice([-2,-1,1,2],128)
    cal=np.repeat(np.eye(32)[np.stack([(start-velocity)%32,start],1)]*rng.choice([.6,1.],(128,2,1)),2,axis=0)
    cal[1::2,0]=0
    labels=np.repeat((start-2*velocity)%32,2)
    assert np.array_equal(z[::2,1],z[1::2,1])
    source={}
    enc=dict(scratch=init[:4])
    for k,t in [('predictive',2),('copy',0)]:
        p=m.pretrain(init,a[:,:2],a[:,t:t+2],False)
        enc[k]=p[:4]
        u=m.predict(enc[k],z[demo,:2])
        source[k]=dict(code=u.tolist(),output=m.predict(p[4:],u).tolist(),actual=z[demo,t:t+2].tolist())
    models={k:train(v+decoder,b[:,:2],y,True,z[:,:2],truth,mask,demo,cal,labels) for k,v in enc.items()}
    return dict(seed=seed,input=z[demo,:2].tolist(),actual=truth[demo].tolist(),source=source,models=models)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(s) for s in range(680,700)],separators=(',',':'))+'\n')
