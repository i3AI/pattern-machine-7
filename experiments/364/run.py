from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.lookahead_v1 import Reader,A,plans,hs,update,forecast,exact,utility

def run(seed):
    g=np.random.default_rng(seed)
    N=3072
    initial=A[g.integers(9,size=1024)]
    noise=g.normal(0,.008,(N,2));sensor=g.normal(0,.03,(N+1,2))
    angle=g.uniform(0,2*np.pi,64)
    goals=np.repeat(np.stack([np.cos(angle),np.sin(angle)],1),32,axis=0)
    scores=[];examples=[];curves=[];detail=[]
    for mode in ['Direct','Roll','Immediate','True']:
        models={h:Reader() for h in (hs if mode=='Direct' else [1])}
        x=v=np.zeros(2)
        y=np.empty_like(sensor);y[0]=sensor[0]
        a=np.empty_like(noise)
        rows=[];records=[]
        for t in range(N):
            if t<1024:a[t]=initial[t]
            else:
                goal=goals[t-1024]
                truth=exact(x,v)
                if mode=='True':p=truth
                else:
                    if t%64==0:update(models,y,a,t)
                    p=forecast(models,mode,y[t-1:t+1])
                ranked=utility(p,goal)
                k=int(ranked.argmin());a[t]=plans[k,0]
                base=utility(truth,goal)
                error=((p-truth[:,:p.shape[1]])**2).sum(2).mean(0)
                records.append(dict(history=y[t-1:t+1].copy(),x=x,v=v,goal=goal,plan=k,pred=p[k],truth=truth[k],best=int(base.argmin()),cost=base[k],minimum=base.min(),estimated=ranked[k]))
            v=.82*v-.07*x+.1*a[t]+noise[t]
            x=x+v
            y[t+1]=x+sensor[t+1]
            if t>=1024:
                loss=((x-goal)**2).sum()
                assert np.allclose(x,truth[k,0]+noise[t])
                rows.append([loss,float(loss<=.04),a[t]@a[t],base[k]-base.min(),*error])
                records[-1].update(actual=x)
        rows=np.array(rows)
        scores.append([rows[:,0].mean(),rows[:,1].reshape(-1,32)[:,24:].mean(),rows[:,2].mean(),rows[:,3].mean()])
        detail.append(rows[:,4:].mean(0))
        curves.append(rows[:,0].reshape(64,32).mean(0))
        examples.append([dict(records[i],step=int(i)) for i in (0,rows[:,3].argmax(),rows[:,0].argmax(),2047)])
    d,r,i,k=np.array(scores)[:,0]
    gates=[d<=.8*i and d<=1.5*k+.02,r<=.8*i and r<=1.5*k+.02,d<=.9*r and scores[0][3]<=.9*scores[1][3]]
    return dict(seed=seed,score=scores,detail=detail,curve=curves,examples=examples,passes=bool(gates[0]),roll=bool(gates[1]),advantage=bool(gates[0] and gates[2]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(36400,36420)],default=lambda x:x.tolist(),allow_nan=False))
