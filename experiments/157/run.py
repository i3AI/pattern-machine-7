from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'156/run.py'))['run']
def predict(m,x,v,test,mode):
    L=128 if mode=='reset' else 1
    M=len(m);g=np.stack(m);w=np.zeros((L,M));w[0]=1/M
    s=np.zeros((L,M,64),int);lookup=np.arange(M)
    probs=[];mass=[]
    for i,n in enumerate(x):
        if i and mode=='reset':
            lost=w[-1].sum();w[1:]=w[:-1]*(1-1/80);w[0]=(lost+(1-lost)/80)/M
            s[1:]=s[:-1].copy();s[0]=0
        if mode=='recent' and i>32:
            j=i-33;idx=g[:,x[j]]
            s[:,lookup,idx]-=2*v[j]-1
            prob=.2+.6/(1+np.exp(-np.log(4)*s[:,lookup,idx]))
            w/=prob if v[j] else 1-prob
            w/=w.sum()
        z=1/(1+np.exp(-np.log(4)*s))
        pp=(z*w[:,:,None]).sum(0)
        probs.append(pp[lookup[:,None],g[:,test]].sum(0));mass.append(w.sum(0))
        q=.2+.6*z[:,lookup,g[:,n]]
        w*=q if v[i] else 1-q;w/=w.sum()
        s[:,lookup,g[:,n]]+=2*v[i]-1
    return np.array(probs),np.array(mass)
def run(seed):
    z=base(seed,True);r=np.random.default_rng(seed+70000);train,test=np.split(r.permutation(64),2)
    timing=z['timing']['individual']['pred'];t=(timing>timing.mean()).astype(int)
    truth=(z['true']>.6).astype(int)
    # A low-pause constant string repeats with probability .575, a high one with .825.
    m=z['maps'];suffix=np.unique(m['given'][4],return_inverse=True)[1]
    blocks=[];ys=[];start=r.integers(2)
    for b in range(10):
        typ='timing' if (b+start)%2 else 'ending'
        y=truth^r.integers(2) if typ=='timing' else r.permutation([0,0,1,1])[suffix]
        count=r.integers(64,97);blocks.append(dict(kind=typ,start=len(ys),count=count));ys.extend([y]*count)
    y=np.array(ys);x=r.choice(train,len(y));a=r.integers(2,size=len(y));v=y[np.arange(len(x)),x]^(r.random(len(x))<.2)
    out=dict(seed=seed,stream=z['stream'][:4097],timing=timing,train=train,test=test,x=x,actions=a,rewards=(a==v).astype(int),blocks=blocks,target=y[:,test],models={})
    full=m['change']+[t]
    for k,maps in dict(switch=full,flat=m['jump']+[t],groups=m['change'],timing=[t],given=m['given']+[truth],lifetime=full,recent=full).items():
        p,w=predict(maps,x,v,test,k if k in ['lifetime','recent'] else 'reset')
        scores=[]
        for block in blocks:
            j=block['start'];u=[]
            for sl in [slice(j,j+8),slice(j+32,j+block['count'])]:
                q=p[sl];actual=y[sl][:,test];acc=np.where(abs(q-.5)<1e-12,.5,(q>.5)==actual).mean()
                u.append(dict(accuracy=acc,reward=.2+.6*acc,error=((q-actual)**2).mean(),mass=w[sl,-1].mean() if k!='groups' else 0.))
            scores.append(u)
        late={typ:np.mean([s[1]['accuracy'] for s,b in zip(scores[1:],blocks[1:]) if b['kind']==typ]) for typ in ['timing','ending']}
        out['models'][k]=dict(maps=maps,pred=p,weights=w,scores=scores,late=late,mean=np.mean(list(late.values())))
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(5900,5920)],default=lambda x:x.tolist(),allow_nan=False))
