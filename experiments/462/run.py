from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s461',here.parent/'461/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
old=prev.old
from pm7.integrated.r462.recall import Recall
from pm7.integrated.r461.channel import integrate

def score(log,ref):
    b,s,r,l,w,z,f=log[9][3:8,:7].mean(0)
    tests=[b<=.65*r,b<=.65*z,f<=.65*r,f<=.65*z,b<=.85*l,b<=.65*w]
    for j in (2,9):
        late=log[j][-32:].mean(0)
        tests.append(late[0]<=1.15*late[2]+.01)
    keep=prev.score([np.column_stack([t[:,:5],t[:,7:12]]) for t in log],ref)['ret']
    return dict(tests=tests,ret=keep,retained=all(keep),recall=all(tests),passes=all(tests+keep),
                viable=log[9][3:8,13].mean()<=.65*z,simple=s<=1.1*b+.01)

def run(a,b,ref,base):
    seed=base['seed'];assert a['seed']==b['seed']==ref['seed']==seed
    u,last,delta=old.prefix(seed,a['original'],b['original'])
    refs=old.Comparisons(u);ch=Recall(seed);log=[];examples=[];events=[];legacy=[];frozen=None;forecasts=[]
    for j,visit in enumerate(prev.stream(seed,last)):
        if j==9:frozen=ch.stored()
        rows=[]
        for k,(x,y) in enumerate(visit):
            p,idx,snap,err=ch.predict(frozen)
            _,_,_,maps,admit=u.step(x[:32],y[:32])
            if admit is not None:legacy.append([j,k,*admit])
            mats,weight,options=integrate(refs,maps,x[:16],y[:16],p)
            rolling=integrate(refs,maps,x[:16],y[:16],p[[2,1,0,3,4]])[0][0]
            query=np.column_stack((np.ones(16),x[32::2]));target=y[32::2];goal=target.mean(0)
            pred=query@np.stack([mats[0],mats[3],rolling,mats[1],mats[4],mats[2]])
            loss=((pred-target)**2).mean((1,2));slow=((p-goal)**2).mean(1)
            delta=max(delta,np.max(np.abs(np.r_[slow[2],loss[2:5]]-np.array(base['log'][j][k])[[0,5,6,9]])))
            h=np.stack(ch.hist)[-3:] if ch.hist else np.zeros((1,8))
            hindsight=min(np.mean((h[-1]@w-goal)**2) for w in [ch.zero,*(frozen if frozen is not None else ch.stored())])
            rows.append(np.r_[slow,loss,hindsight,idx,snap,len(ch.bank),weight[0]])
            if k in (0,3,7,len(visit)-1):
                examples.append(dict(j=j,k=k,h=h,slow=p,goal=goal,err=err,x=x[:16],y=y[:16],options=options,query=query,target=target,pred=pred))
            forecasts.append(p)
            event=ch.observe(y[:32].mean(0))
            if event is not None:events.append([j,k,*event])
            refs.step(x[:32],y[:32])
        log.append(np.stack(rows))
    assert delta<1e-9 and np.allclose(legacy,base['events'])
    return dict(seed=seed,initial=last,log=log,examples=examples,delta=delta,events=events,frozen=frozen,forecasts=forecasts,**score(log,ref))
if __name__=='__main__':
    data=[json.loads((here.parent/str(n)/'results.json').read_text()) for n in (448,450,452,461)]
    (here/'results.json').write_text(json.dumps([run(*v) for v in zip(*data)],default=lambda x:x.tolist(),allow_nan=False))
