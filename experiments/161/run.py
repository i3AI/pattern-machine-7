from pathlib import Path
import numpy as np,json
here=Path(__file__).resolve().parent
def ev(s):
    v=s*np.log(4)/2
    return np.logaddexp(v,-v)-np.log(2)
def post(s):return 1/(1+np.exp(-s*np.log(4)))
def solve(s,q,y,perfect=False):
    A,B=s[:,:,0],s[:,:,1];k=A.shape[1]
    if perfect:
        equal=np.all(A==B,axis=1);flip=np.all(A!=B,axis=1)
        w=(equal|flip)/(1+2.**(1-k));keep=np.where(equal,1.,np.where(flip,0.,.5));a=q.astype(float)
    else:
        same=ev(A+B).sum(1);opp=ev(A-B).sum(1);ind=(ev(A)+ev(B)).sum(1)
        both=np.logaddexp(same,opp)
        keep=np.exp(same-both);w=1/(1+np.exp(ind+np.log(2)-both));a=post(q)
    shared=keep*a+(1-keep)*(1-a)
    models={}
    for key,p in dict(shared=shared,independent=np.full(len(y),.5),mixture=.5+w*(shared-.5),hard=np.where(w>.5,shared,.5)).items():
        p=np.clip(p,0,1)
        models[key]=dict(error=((p-y)**2).mean(),risk=.25+((p-.5)**2).mean(),accuracy=np.where(abs(p-.5)<1e-12,.5,(p>.5)==y).mean(),confidence=np.maximum(p,1-p).mean(),pred=p[:8])
    return dict(mass=w.mean(),weight=w[:8],keep=keep[:8],target=y[:8],inputs=s[:8],low=q[:8],models=models)
def run(seed):
    r=np.random.default_rng(seed);n=512
    base=r.integers(2,size=(n,25));flip=r.integers(2,size=(n,1));free=r.integers(2,size=(n,25))
    actions=r.integers(2,size=(n,25,2,8));noise=r.random(actions.shape)<.2
    out=dict(seed=seed)
    for w,high in [('shared',base^flip),('independent',free)]:
        y=np.stack([base,high],2);v=y[:,:,:,None]^noise
        row={}
        for k in [3,6,12,24]:
            l=24//k;u=v[:,:k,:,:l];q=v[:,-1,0,:]
            z=solve((2*u-1).sum(3),(2*q-1).sum(1),high[:,-1])
            z.update(perfect=solve(y[:,:k],base[:,-1],high[:,-1],True),actions=actions[:8,:k,:,:l],rewards=(actions[:8,:k,:,:l]==u[:8]).astype(int),last=actions[:8,-1,0],paid=(actions[:8,-1,0]==q[:8]).astype(int))
            row[str(k)]=z
        out[w]=row
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(6300,6320)],default=lambda x:x.tolist(),allow_nan=False))
