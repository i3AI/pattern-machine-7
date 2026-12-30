from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s463',here.parent/'463/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r464.transfer import *
from pm7.integrated.r462.recall import fit as solve
names=['Transfer','Current','Persist','Lifetime','Snap','Products','Broken','Exact','Hindsight']
cases=['A','B','Gain A','Gain B','Foreign']
scale=np.tile([.5,1.5],4)
def recover(base):
    seed=base['seed'];ch=prev.Forward(seed);t=0;events=[]
    for j,visit in enumerate(prev.stream(seed,np.array(base['initial']))):
        for k,(_,y) in enumerate(visit):
            p,h=ch.predict_all()
            for a,b in zip(('bank','snap','choice','sample','rb'),base['choices'][t]):assert np.array_equal(h[a],b)
            assert np.allclose(((p-y[32::2].mean(0))**2).mean(1),base['log'][j][k][:8])
            if ch.learn(y[:32].mean(0)) is not None:events.append([j,k])
            t+=1
    assert events==[z[:2] for z in base['events']]
    return ch.stored(),ch.snap,solve(ch.life)

def devices(seed):
    r=np.random.default_rng([seed,461]);r.normal(size=8)
    shift=.94*np.roll(np.eye(8),1,axis=1)*r.choice([-1.,1.],8)
    rng=np.random.default_rng([seed,464])
    ortho=lambda:np.linalg.qr(rng.normal(size=(128,8,8)))[0]
    m=ortho();foreign=.94*ortho()
    x=rng.normal(size=(128,50,8))*scale
    noise=.2*rng.normal(size=x.shape)
    for j,w in enumerate([shift,-shift,shift,-shift,foreign]):
        h=m*(2 if j in (2,3) else 1);n=noise*(2 if j in (2,3) else 1)
        yield x[:,:32],x[:,:32]@h+n[:,:32],x[:,32:34],x[:,32:34]@h@w+n[:,32:34],x[:,34:],x[:,34:]@h@w+n[:,34:],h,w
def evaluate(args,bank,snap,life):
    x,y,u,v,q,t,h,w=args
    priors,idx,err,o=propose(x,y,u,v,bank,snap,life)
    priors.append(priors[2]@w)
    mats=np.stack([fit(u,v,2,z) for z in priors],1)
    pred=q[:,None]@mats
    options=fit(u[:,None],v[:,None],2,o)
    allpred=q[:,None]@options
    best=((allpred-t[:,None])**2).mean((2,3)).argmin(1)
    pred=np.concatenate((pred,allpred[np.arange(len(x)),best][:,None]),1)
    losses=((pred-t[:,None])**2).mean(3)
    risk=(((o-(h@w)[:,None])*scale[None,None,:,None])**2).sum((2,3))
    ex=[]
    for i in sorted(set([0,64,127,*np.where(losses[:,0].mean(1)>losses[:,1].mean(1))[0][:1]])):
        ex.append(dict(i=i,x=x[i],y=y[i],u=u[i],v=v[i],q=q[i],target=t[i],pred=pred[i],errors=err[i],risk=risk[i],before=q[i]@priors[2][i],old=q[i]@h[i]))
    return dict(loss=losses.mean(2),first=losses[:,:,0],avg=losses.mean((0,2)),idx=idx,best=best,correct=idx==risk.argmin(1),
                lower=((q@priors[2]-q@h)**2).mean(),examples=ex)
def score(rows):
    x=np.stack([r['avg'] for r in rows])
    a=x[:4]
    first=np.stack([np.mean(r['first'],0) for r in rows[:4]])
    checks=[a[:,0]<=a[:,j]*k for j,k in [(1,.5),(3,.5),(6,.5),(5,.75)]]
    return dict(checks=checks,passes=np.all(checks),first=np.all(first[:,0]<=.6*first[:,1]),safe=x[4,0]<=1.1*x[4,1],
                simple=np.all(a[:,4]<=1.1*a[:,0]),opportunity=np.all(a[:,8]<=.5*a[:,1]))
def run(base):
    bank,snap,life=recover(base)
    rows=[evaluate(z,bank,snap,life) for z in devices(base['seed'])]
    return dict(seed=base['seed'],bank=bank,snap=snap,life=life,rows=rows,**score(rows))
if __name__=='__main__':
    data=json.loads((here.parent/'463/results.json').read_text())
    (here/'results.json').write_text(json.dumps([run(v) for v in data],default=lambda x:x.tolist(),allow_nan=False))
