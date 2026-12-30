from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s481',here.parent/'481/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r482.repeat import extract,prepare,issue
names=['Repeat','Forecast','Random','Pool','Informed','Short','Dense','Cut']
def world(q):
    seed=q['seed'];rng=np.random.default_rng([seed,482])
    kind=rng.permutation([0]*4+[1]*4);sign=rng.choice([-1,1],8)
    mix=np.linalg.qr(rng.normal(size=(8,8)))[0]
    Q=np.linalg.qr(np.random.default_rng([seed,478]).normal(size=(16,16)))[0]
    pairs=np.array([(a,b) for a in [-1.5,-.5,.5,1.5] for b in [-1.5,-.5,.5,1.5] if abs(a*b)<2])
    def echo(x,kinds,signs):
        out=np.zeros(x.shape[:-1])
        for lag,(k,w) in enumerate(zip(kinds,signs),1):out[:,lag:]+=.5*w*x[:,:-lag,k]
        return out[:,:,None]
    def draw(n,t,test):
        def share(x):return np.repeat(x,4,axis=0) if test else x
        def noise(width):return share(rng.normal(size=(n,t*12,width)))
        d=share(pairs[rng.integers(12,size=(n,t))])
        if test:d[:,16]=np.tile([[1.5,1.5],[-1.5,1.5],[1.5,-1.5],[-1.5,-1.5]],(n,1))
        slow=np.concatenate([d,echo(d,kind,sign),share(rng.normal(size=(n,t,5)))],2)@mix
        fast=noise(2);fast.reshape(len(d),t,12,2)[:,:,:4]=slow.reshape(len(d),t,4,2)
        latent=np.concatenate([fast,echo(fast,q['kind'],q['sign']),noise(5)],2)@q['mix']
        aux=np.concatenate([latent,noise(8)],2)@Q+.2*noise(16)
        observed=latent+.2*noise(8);target=latent+.2*noise(8)
        mask=share(np.repeat(rng.random((n,(t*12+8)//9,8)).argsort(2).argsort(2)>=2,9,axis=1)[:,:t*12])
        state=np.where(mask,observed,aux@np.array(q['receptor']).T)
        active=lambda a:a.reshape(len(d),t,12,8)[:,:,:4]
        return slow,active(state),active(target)
    return kind,draw(1,536,False),draw(128,25,True)

def paths(q,slow,state):
    w=np.linalg.svd(np.array(q['model']['full'])[-8:])[0][:,:2]
    r=np.linalg.qr(np.random.default_rng([q['seed'],482,1]).normal(size=(8,2)))[0]
    pair=lambda a:a.reshape(*a.shape[:2],-1)
    rep=pair(state@extract(q).T)
    return [rep,pair(state@w),pair(state@r),state.mean(2),slow,rep,pair(state)]

def run(q):
    kind,(s,a,_),(t,b,out)=world(q)
    A=paths(q,s,a);B=paths(q,t,b)
    y=prepare(A[6])[1];target=prepare(out.reshape(len(out),25,32))[1]
    pred=[];ids=[];msg=[]
    for j,(x,z) in enumerate(zip(A,B)):
        p,off,g,m=issue(x,z,y,q['seed'],j<5);pred.append(p)
        if j<5:ids.append(g);msg.append(m)
        if j==0:cut=off
    p=np.stack([*pred,cut],1)
    loss=((p-target[:,None])**2).mean((0,2,3))
    index=np.arange(len(p))
    relevant=[];irrelevant=[];energy=[]
    for i,k in enumerate(kind):
        change=target[index^(1+k),i]-target[:,i]
        relevant.append(((p[index^(1+k),:,i]-p[:,:,i]-change[:,None])**2).mean((0,2)))
        irrelevant.append(((p[index^(2-k),:,i]-p[:,:,i])**2).mean((0,2)))
        energy.append((change**2).mean())
    rat=np.array([np.mean(v,0)/np.mean(energy) for v in (relevant,irrelevant)])
    checks=np.stack([np.r_[[np.array_equal(np.equal.outer(kind,kind),np.equal.outer(g,g)) for g in ids],True,True,True],rat[0]<=.30,rat[1]<=.15,loss<=1.05*loss[5]+.005,loss<=.98*loss[7]])
    return dict(seed=q['seed'],kind=kind,groups=ids,loss=loss,ratio=rat,energy=energy,checks=checks,passed=checks.all(0),gain=loss[0]<=.95*loss[6],inputs=[z[:12,8:17] for z in B],message=np.stack(msg,1)[:12],pred=p[:12],target=target[:12])
if __name__=='__main__':
    data=[run(q) for q in json.loads((here.parent/'481/results.json').read_text())]
    (here/'results.json').write_text(json.dumps(data,default=lambda x:x.tolist(),allow_nan=False))
