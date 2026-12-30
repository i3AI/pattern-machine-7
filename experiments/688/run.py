from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r688.unit import Net
import copy
def world(k):
    r=np.random.default_rng([688,k])
    def probs():
        sign=r.permutation([1,-1]*12)
        return .5+sign*r.choice([.15,.45],24)
    C=probs();kind=r.permutation(np.repeat(np.arange(3),8))
    sign=r.choice([-1,1],24);A=.5+.45*sign;D=.5+sign*np.choose(kind,[-.45,.45,0])
    def draw(n,res,start,rate):
        shape=(n*16,16)
        c=r.integers(24,size=shape);b=(r.choice(res,shape)+4*r.integers(6,size=shape)-c)%24
        renew=r.random(shape)<rate
        prop=np.where(r.random(shape)<C[c],1,-1)
        ids=np.maximum.accumulate(np.where(renew,np.arange(1,n*16+1)[:,None],0),0)
        rule=np.vstack([start,prop])[ids,np.arange(16)]
        flip=rule!=np.vstack([start,rule[:-1]])
        y=np.where(r.random(shape)<np.where(rule>0,A[b],D[b]),1,-1)
        h=r.integers(2,size=shape);l=y*np.where(r.random(shape)<np.where(h,.94,.58),1,-1)
        items=[v.reshape(n,16,16) for v in [c,b,l,h,y,renew,np.full(shape,rate),flip]]
        return list(zip(*items)),rule[-1]
    state=r.choice([-1,1],16)
    for t in range(4):
        rate=[.04,.55][(t+k)%2]
        tr,state=draw(192,[1,2,3] if t<2 else [1,2],state,rate)
        yield tr,draw(32,[0],state,rate)[0],draw(32,[3],state,rate)[0]
def summarize(H,k):
    cost=[]
    for j in range(2):
        a=H[(k+j)%2::2]
        cost.extend([a[:,128:192,0].mean((0,1)),a[-1,192:224,0].mean(0),a[-1,224:,0].mean(0),a[0,224:,0].mean(0)])
    cost.append((cost[1]+cost[5])/2)
    cost.append(H[1:,:16,0].mean((0,1)))
    for i in [1,2]:
        cost.append(H[:,128:192,i].sum((0,1))/H[:,128:192,3 if i==1 else 4,0].sum())
    return np.stack(cost)
def run(k):
    net=Net(k);scores=[];cases=[];rates=[]
    for paths in world(k):
        line=[];r=[];period=[]
        for mode,blocks in enumerate(paths):
            agent=net if mode==0 else copy.deepcopy(net)
            worst=-1;examples=[]
            for t,data in enumerate(blocks):
                r.append(float(agent.h[0]))
                p,V=agent.block(data,mode==0)
                c,b,l,h,y,reset,rate,flip=data
                loss=(p-(y>0))**2
                line.append(np.stack([loss.mean((1,2)),loss[:,flip].sum(1),loss[:,~flip].sum(1),np.full(10,flip.sum()),np.full(10,(~flip).sum())]))
                if mode and loss[0].max()>worst:
                    def sample(i,j):
                        return dict(t=t,i=int(i),j=int(j),input=[float(v[i,j]) for v in data],features=[v[:,i,j] for v in V[:-1]],last=V[-1][i,j],pred=p[:,i,j])
                    if not examples:examples.append(sample(0,0))
                    examples[1:]=[sample(*np.unravel_index(loss[0].argmax(),(16,16)))];worst=loss[0].max()
            if mode:period.append(examples)
        rates.append(r);scores.append(line);cases.append(period)
    H=np.stack(scores);cost=summarize(H,k)
    return dict(k=k,cost=cost,data=cases,rates=rates,win=cost[:,0]<cost[:,1]),H
def stats(rows):
    idx=np.random.default_rng([688,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

