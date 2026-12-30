from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s462',here.parent/'462/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
old=prev.old
from pm7.integrated.r463.forward import Forward
from pm7.integrated.r461.channel import integrate

def stream(seed,last):
    visits=prev.prev.stream(seed,last)
    r=np.random.default_rng([seed,461]);r.normal(size=8);sign=-r.choice([-1.,1.],8)
    rng=np.random.default_rng([seed,463]);z=rng.normal(size=8);end=np.zeros(8);pairs=[]
    for _ in range(192):
        z=.94*sign*np.roll(z,1)+np.sqrt(1-.94**2)*rng.normal(size=8)
        y=z+rng.normal(size=(64,8));pairs.append((np.vstack((end,y[:-1])),y));end=y[-1]
    return [*visits[:3],pairs[:128],*visits[3:],pairs[128:]]

def score(log,ref):
    tests=[];simple=[];oracle=[];ret=[]
    for j in (10,11):
        win=log[j][3:8];v=win.mean(0)
        tests.extend([v[0]<=.65*v[k] for k in [1,3,5,4,6]]+[win[:,12].sum()>=3])
        simple.append(v[2]<=1.1*v[0]+.01);oracle.append(v[8]<=.65*v[5])
    for j in (2,3,10,11):
        v=log[j][-32:].mean(0)
        tests.append(v[0]<=1.15*v[3]+.01)
    for j in range(4,10):
        for sl in ([slice(-32,None)] if j<6 else [slice(2,10),slice(-16,None)]):
            ret.append(log[j][sl,9].mean()<=1.15*np.array(ref['log'][j-2])[sl,0].mean()+.01)
    return dict(tests=tests,ret=ret,recall=all(tests),retained=all(ret),passes=all(tests+ret),simple=all(simple),viable=all(oracle))

def run(a,b,ref):
    seed=ref['seed'];assert a['seed']==b['seed']==seed
    u,last,delta=old.prefix(seed,a['original'],b['original'])
    refs=old.Comparisons(u);ch=Forward(seed);log=[];examples=[];events=[];legacy=[];choices=[]
    for j,visit in enumerate(stream(seed,last)):
        rows=[]
        for k,(x,y) in enumerate(visit):
            p,info=ch.predict_all()
            if k==0:known=set(info['bank'][1:-1])
            _,_,_,maps,event=u.step(x[:32],y[:32])
            if event is not None:legacy.append([j,k,*event])
            mats,weight,options=integrate(refs,maps,x[:16],y[:16],p)
            query=np.column_stack((np.ones(16),x[32::2]));target=y[32::2];goal=target.mean(0)
            pred=query@mats[[0,1,4]]
            loss=((pred-target)**2).mean((1,2));slow=((p-goal)**2).mean(1)
            if j<2:delta=max(delta,abs(loss[1]-ref['log'][j][k][0]))
            oracle=((info['x'][:-1]-goal)**2).mean(1).min()
            rows.append(np.r_[slow,oracle,loss,float(info['choice'] in known),weight[0]])
            if k in (0,3,7,len(visit)-1):
                examples.append(dict(j=j,k=k,h=np.stack(ch.hist)[-3:] if ch.hist else np.zeros((1,8)),slow=p,goal=goal,
                  x=x[:16],y=y[:16],options=options,query=query,target=target,pred=pred))
            choices.append([info['bank'],info['snap'],info['choice'],info['sample'],info['rb']])
            admitted=ch.learn(y[:32].mean(0))
            if admitted is not None:events.append([j,k,*admitted[:2]])
            refs.step(x[:32],y[:32])
        log.append(np.stack(rows))
    assert delta<1e-9
    return dict(seed=seed,initial=last,log=log,examples=examples,delta=delta,events=events,legacy=legacy,choices=choices,**score(log,ref))
if __name__=='__main__':
    data=[json.loads((here.parent/str(n)/'results.json').read_text()) for n in (448,450,452)]
    (here/'results.json').write_text(json.dumps([run(*v) for v in zip(*data)],default=lambda x:x.tolist(),allow_nan=False))
