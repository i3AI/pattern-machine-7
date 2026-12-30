from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r687.unit import Net
def world(k):
    r=np.random.default_rng([687,k])
    def probs():
        sign=r.permutation([1,-1]*12)
        return .5+sign*r.choice([.15,.45],24)
    C=probs();kind=r.permutation(np.repeat(np.arange(3),8))
    sign=r.choice([-1,1],24);A=.5+.45*sign;D=.5+sign*np.choose(kind,[-.45,.45,0])
    def draw(n,res):
        c=r.integers(24,size=n)
        b=(r.choice(res,(n,8))+4*r.integers(6,size=(n,8))-c[:,None])%24
        rule=np.where(r.random(n)<C[c],1,-1)
        y=np.where(r.random(b.shape)<np.where(rule[:,None]>0,A[b],D[b]),1,-1)
        h=r.integers(2,size=b.shape)
        l=y*np.where(r.random(b.shape)<np.where(h,.94,.58),1,-1)
        return c,b,l,h,y
    return C,A,D,kind,[draw(2048,[1,2,3]),draw(2048,[1,2])],[draw(512,[0]),draw(512,[3])]
def run(k):
    C,A,D,kind,train,test=world(k);net=Net(k)
    cost=[];data=[];scores=[];fits=[]
    for phase in train:
        for args in zip(*phase):net.learn(*args)
        P=net.setting.read(slice(None));M=net.plus.read(slice(None));N=net.minus.read(slice(None));N[3]=1-M[3]
        fits.append(dict(P=P,M=M,N=N,R=net.light.read(slice(None)),T=net.pairs.read(slice(None))))
        for c,b,l,h,y in test:
            p,state,match,minus,tab,wrong=net.test(c,b,l,h,y,C,A,D)
            loss=(p-(y>0))**2
            conflict=(h==1)&((p[7]-.5)*l<0)
            cost.extend([loss.mean((1,2)),loss[:,:,0].mean(1),loss[:,:,1:].mean((1,2)),loss[:,conflict].mean(1)])
            cost.extend([loss[:,kind[b]==v].mean(1) for v in range(3)])
            scores.append(loss)
            def sample(i):
                return dict(i=int(i),c=int(c[i]),b=b[i],l=l[i],h=h[i],y=y[i],state=state[:,i],match=match[:,i],minus=minus[:,i],tab=tab[i],wrong=wrong[i],p=p[:,i])
            data.append(dict(count=int(conflict.sum()),cases=[sample(0),sample(loss[0].argmax()//8)]))
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,kind=kind,fit=fits,win=cost[:,0]<cost[:,1]),np.stack(scores)
def stats(rows):
    idx=np.random.default_rng([687,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

