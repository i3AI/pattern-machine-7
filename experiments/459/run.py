from pathlib import Path
import json,sys
from importlib import import_module
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r456.relations import *
from pm7.integrated.r457.questions import *
from pm7.integrated.r458.effects import *
from pm7.integrated.r459.dynamics import *
samples=import_module('experiments.458.run').samples
names=['Transfer','Local','Detail','Hold','Wrong','Lower','Table']
def setup(seed,prev):
    e,b,t,a,d,data=samples(seed-100)
    (u,ak,_,_),(v,bk,_,_)=[h[1] for h in data]
    wa=train(u,ak);wb=train(v,bk)
    pa=project(u[:-1],wa,'Effect');pb=project(v[:-1],wb,'Effect')
    bankA=projected_bank(u,wa,pa)
    q=questions(bankA[:-1],'Greedy',seed)
    assert np.array_equal(q,prev['methods'][0]['q'])
    encode=lambda z:read(projected_bank(z,wb,pb),q).astype(float)
    A=read(bankA,q).astype(float);B=encode(v)
    maps=[fit(A,ak),fit(B,bk),fit(np.hstack((B,v)),bk)]
    return e,b[1],data[1][3],wb,encode,maps,Table(A,ak)
def trials(seed,e,b,o):
    rng=np.random.default_rng(seed)
    start=np.repeat(np.arange(24),81);acts=np.tile(paths[40:],(24,1))
    phase=rng.integers(3,size=len(start))
    photo=lambda s,j:b[s]+o[j]+.2*rng.normal(size=(len(s),48))
    x=photo(start,phase);gallery=photo(np.arange(24),rng.integers(3,size=24))
    s=start.copy();targets=[]
    for h,k in enumerate(acts.T,1):
        s=e[s,k]
        if h in (1,4):targets.append((s,photo(s,(phase+h)%3)))
    return x,acts,gallery,targets
def gate(acc,mse,j):
    z=acc[:,j]
    return [z>=.75,z>=acc[:,5]-.10,z>=acc[:,1]-.05,z>=acc[:,3]+.25,z>=acc[:,4]+.25,mse[:,j]<=.5*mse[:,3]]
def run(seed,prev):
    e,b,o,wb,encode,maps,table=setup(seed,prev)
    x,acts,photos,targets=trials(seed,e,b,o)
    c=encode(x);gallery=encode(photos)
    h=[c,c,np.hstack((c,x)),c,c,x,c];out=[]
    for n,k in enumerate(acts.T,1):
        h=[*[step(bias(h[i]),maps[i],k) for i in range(3)],c,step(bias(h[4]),maps[0],2-k),step(h[5],wb,k),table.step(h[6],k)]
        if n not in (1,4):continue
        goal,pic=targets[len(out)];target=encode(pic)
        pred=np.stack([*map(lambda z:z[:,:24],h[:5]),encode(h[5]),h[6]],1)
        rooms=np.stack([closest(z,gallery) for z in pred.transpose(1,0,2)],1)
        err=((pred-target[:,None])**2).mean(2)
        ex=[]
        for i in sorted(set([0,len(x)//2,len(x)-1,*np.where(rooms[:,0]!=goal)[0][:1]])):
            ex.append(dict(i=i,x=x[i],code=c[i],actions=acts[i,:n],outputs=pred[i],target=target[i],photo=pic[i],raw=h[5][i],detail=h[2][i,24:]))
        out.append(dict(goal=goal,rooms=rooms,err=err,acc=(rooms==goal[:,None]).mean(0),mse=err.mean(0),examples=ex))
    acc,mse=[np.stack([v[key] for v in out]) for key in ['acc','mse']]
    return dict(seed=seed,out=out,gallery=gallery,acc=acc,mse=mse,initial=(closest(c,gallery)==np.repeat(np.arange(24),81)).mean(),
                unique=len(np.unique(gallery,axis=0)),passes=np.all(gate(acc,mse,0)),lookup=np.all(gate(acc,mse,6)),viable=min(acc[:,5])>=.8)
if __name__=='__main__':
    prev=json.loads((here.parent/'458/results.json').read_text())
    (here/'results.json').write_text(json.dumps([run(seed,v) for seed,v in enumerate(prev,45900)],default=lambda x:x.tolist(),allow_nan=False))
