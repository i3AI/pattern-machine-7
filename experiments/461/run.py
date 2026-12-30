from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s452',here.parent/'452/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
old=prev.old
from pm7.integrated.r461.channel import Channel,integrate

def stream(seed,last):
    visits=list(old.stream(seed,last))
    rng=np.random.default_rng([seed,461]);z=rng.normal(size=8);sign=rng.choice([-1.,1.],8)
    pairs=[];end=visits[1][-1][1][-1]
    for _ in range(192):
        z=.94*sign*np.roll(z,1)+np.sqrt(1-.94**2)*rng.normal(size=8)
        y=z+rng.normal(size=(64,8));pairs.append((np.vstack((end,y[:-1])),y));end=y[-1]
    return [*visits[:2],pairs[:128],*visits[2:],pairs[128:]]

def score(log,ref):
    slow=[];near=[];ret=[]
    for j in (2,9):
        a,b,c,d,e=log[j][-32:,:5].mean(0)
        slow.extend([a<=.5*c,a<=.5*d,a<=1.1*b])
        a,b,c,d,e=log[j][-32:,5:10].mean(0)
        near.extend([a<=.9*b,a<=.9*c,a<=1.1*e])
    for j in range(3,9):
        for sl in ([slice(-32,None)] if j<5 else [slice(2,10),slice(-16,None)]):
            ret.append(log[j][sl,5].mean()<=1.15*np.array(ref['log'][j-1])[sl,0].mean()+.01)
    return dict(slow=slow,near=near,ret=ret,passes=all(slow+near+ret),forecast=all(slow),benefit=all(near),retained=all(ret))

def run(a,b,ref):
    seed=ref['seed'];assert a['seed']==b['seed']==seed
    u,last,delta=old.prefix(seed,a['original'],b['original'])
    refs=old.Comparisons(u);ch=Channel();log=[];examples=[];events=[]
    for j,visit in enumerate(stream(seed,last)):
        rows=[]
        for k,(x,y) in enumerate(visit):
            slow=ch.forecast()
            # The seven returned proposals depend only on prior state.
            _,_,_,maps,event=u.step(x[:32],y[:32])
            mats,weight,options=integrate(refs,maps,x[:16],y[:16],slow)
            query=np.column_stack((np.ones(16),x[32::2]));target=y[32::2]
            pred=query@mats
            loss=((pred-target)**2).mean((1,2))
            if j<2:delta=max(delta,abs(loss[1]-ref['log'][j][k][0]))
            if event is not None:events.append([j,k,*event])
            rows.append(np.r_[((slow-target.mean(0))**2).mean(1),loss,weight])
            if k in (0,2,7,len(visit)-1):
                examples.append(dict(j=j,k=k,prev=ch.history[-1] if ch.history else None,slow=slow,goal=target.mean(0),
                    x=x[:16],y=y[:16],options=options,query=query,target=target,pred=pred))
            refs.step(x[:32],y[:32]);ch.learn(y[:32])
        log.append(np.stack(rows))
    assert delta<1e-9
    return dict(seed=seed,initial=last,log=log,examples=examples,delta=delta,events=events,**score(log,ref))
if __name__=='__main__':
    data=[json.loads((here.parent/str(n)/'results.json').read_text()) for n in (448,450,452)]
    out=[run(*args) for args in zip(*data)]
    (here/'results.json').write_text(json.dumps(out,default=lambda x:x.tolist(),allow_nan=False))
