from pathlib import Path
import itertools,json,sys,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.common_v1 import Common
from worlds import flight,sound,panel

def run(seed):
    learner=Common(seed)
    f,ft,goal,land=flight(seed)
    s,st=sound(seed+100000)
    b,bt=panel(seed+200000)
    domains=[f,s,b]
    tests=ft+st+bt
    order=list(itertools.permutations(range(3)))[(seed-36600)%6]
    stages=[];examples=[];curve=[]
    for stage,domain in enumerate(order):
        tasks=domains[domain]
        for slugs in ([list(tasks)] if domain==0 else [[k] for k in tasks]):
            for start in range(0,len(tasks[slugs[0]][0]),1024):
                for name in slugs:
                    p,q,y=tasks[name];i=slice(start,start+1024)
                    learner.update(name,p[i],q[i],y[i])
                curve.append([slugs[-1],start+1024,len(learner.tasks)])
        scores={};cost=None
        for tag,name,(p,q,y) in tests:
            if name not in learner.tasks:continue
            pred=learner.predict(name,p,q)
            loss=((pred-y[:,None])**2).sum(2)
            scores[tag]=loss.mean(0)
            if name=='Far':
                z=pred.reshape(len(goal),9,5,2)
                choices=((z-goal[:,None,None])**2).sum(3).argmin(1)
                decision=((land[np.arange(len(goal))[:,None],choices]-goal[:,None])**2).sum(2)
                cost=decision.mean(0)
            if stage==2:
                for j in [0,loss[:,0].argmax(),(loss[:,0]-loss[:,1]).argmax()]:
                    e=dict(tag=tag,index=j,x=p[j].reshape(9,5)[:-1,-1],action=p[j,-5:-1],other=q[j,:-1],codes=[p[j]@u for u in learner.bases(name)[:4]],pred=pred[j],truth=y[j],loss=loss[j])
                    if name=='Far':
                        k=j//9
                        e.update(goal=goal[k],choice=choices[k],land=land[k],decision=decision[k])
                    examples.append(e)
        stages.append(dict(scores=scores,cost=cost,rank=np.linalg.matrix_rank(learner.shared)))
    final=np.stack(list(scores.values()))
    initial=np.stack([next(s['scores'][k] for s in stages if k in s['scores']) for k in scores])
    gates=[]
    for j in (0,1):
        gates.append([np.all(final[:,j]<=1.5*final[:,k]+.01) for k in (2,4)]+[np.all(final[:,j]<=1.5*initial[:,j]+.01),cost[j]<=1.15*cost[4]+.02,np.all(final[:,j]<=.8*final[:,3])])
    return dict(seed=seed,order=order,stages=stages,examples=examples,curve=curve,initial=initial,final=final,gates=gates,passes=bool(all(gates[0])),fair=bool(all(gates[1])))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(36600,36620)],default=lambda x:x.tolist(),allow_nan=False))
