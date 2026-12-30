from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
old=runpy.run_path(str(here.parent/'157/run.py'))
base,predict=old['base'],old['predict']
alg=runpy.run_path(str(here.parent/'155/run.py'))
cluster,add=alg['cluster'],alg['add']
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
    rng=np.random.default_rng(seed+100000);obs=out['stream']
    maps=dict(movement=m['change'],special=m['change']+[t],given=m['given']+[truth],core=m['change'][:],bank=m['change'][:],blind=m['change'][:],flat=m['jump'][:])
    questions=[]
    for level,g in enumerate(m['change']):
        h=np.unique(g,return_inverse=True)[1];u=h[obs];n=h.max()+1
        for j in range(9):
            cat=np.arange(n) if not j else rng.permutation(n)%2
            change=(cat[u[1:]]!=cat[u[:-1]]).astype(int)
            C=np.bincount(2*u[:-1]+change,minlength=n*2).reshape(n,2)
            candidate=cluster(C)[h]
            questions.append(dict(level=level,cat=cat,counts=C,map=candidate))
            for key in ['bank','blind' if j else 'core']+(['flat'] if not level else []):add(maps[key],candidate)
    out['questions']=questions
    out['target']=out['target'][:,:3]
    for k,ms in maps.items():
        p,w=predict(ms,x,v,test,'recent')
        scores=[]
        for block in blocks:
            j=block['start'];u=[]
            for sl in [slice(j,j+8),slice(j+32,j+block['count'])]:
                q=p[sl];actual=y[sl][:,test];acc=np.where(abs(q-.5)<1e-12,.5,(q>.5)==actual).mean()
                u.append(dict(accuracy=acc,reward=.2+.6*acc,error=((q-actual)**2).mean(),extra=w[sl,len(m['change']):].sum(1).mean() if k in ['core','bank','blind'] else None))
            scores.append(u)
        late={typ:np.mean([s[1]['accuracy'] for s,b in zip(scores[1:],blocks[1:]) if b['kind']==typ]) for typ in ['timing','ending']}
        out['models'][k]=dict(maps=ms,pred=p[:,:3],best=w.argmax(1),mass=w.max(1),scores=scores,late=late,mean=np.mean(list(late.values())))
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(6000,6020)],default=lambda x:x.tolist(),allow_nan=False))
