"""Two applications of predictive equivalence vs one long-horizon grouping."""
from pathlib import Path
import json
import numpy as np

def norm(m):
    s=m.sum(1,keepdims=True)
    return m/np.where(s,s,1)

def table(x,y,n):
    h=np.zeros((n,n))
    np.add.at(h,(x,y),1)
    return norm(h)

def group(p):
    overlap=np.minimum(p[:,None],p[None,:]).sum(2)
    code=np.arange(len(p))
    for i,j in zip(*np.where(overlap>=.5)):
        code[code==code[j]]=code[i]
    return np.unique(code,return_inverse=True)[1]

def quality(code,target):
    same=np.triu(code[:,None]==code,1)
    real=np.triu(target[:,None]==target,1)
    tp=(same&real).sum()
    return dict(groups=len(set(code)),precision=float(tp/max(same.sum(),1)),recall=float(tp/real.sum()))

def run(seed):
    rng=np.random.default_rng(seed)
    images=rng.choice(65536,64,replace=False)
    ids=rng.permutation(64).reshape(16,4)
    place=np.argsort(ids.flatten())//4
    region=place//4
    ax=rng.integers(64,size=2048)
    ay=ids[(place[ax]+1)%16,rng.integers(4,size=len(ax))]
    ap=table(ax,ay,64)
    first=group(ap)
    K=len(set(first))
    bx=rng.integers(64,size=2048)
    by=ids[4*((region[bx]+1)%4)+rng.integers(4,size=len(bx)),place[bx]%4]
    places=np.array([rng.permutation(4)+4*i for i in range(4)])
    train=ids[places[:,:2]].flatten()
    test=ids[places[:,2:]].flatten()
    assert not set(place[train])&set(place[test])
    dest=rng.permutation(4)[np.arange(16)//4]
    goals={'shared':dest[place],'shuffled':rng.permutation(dest)[place]}
    cx=rng.choice(train,512)
    pick=rng.integers(16,size=len(cx))
    demo=test[::8]
    history=[]
    for n in [128,512,2048]:
        bp=table(bx[:n],by[:n],64)
        upper=table(first[bx[:n]],first[by[:n]],K)
        comp=norm(bp@ap)
        codes=dict(twice=group(upper)[first],first=first,raw=group(bp),flat=group(comp),ideal=region)
        results={}
        for k,c in codes.items():
            result=quality(c,region)
            result['keys']=c[demo].tolist()
            for task,goal in goals.items():
                y=ids.reshape(4,16)[goal[cx],pick]
                h=np.zeros((len(set(c)),64))
                np.add.at(h,(c[cx],y),1)
                a=h[c[test]]
                a[a.sum(1)==0]=h.sum(0)
                q=norm(a)
                truth=(region[None,:]==goal[test,None])/16
                result[task]=dict(error=np.abs(q-truth).sum(1).mean()/2,
                  acc=(region[q.argmax(1)]==goal[test]).mean(),output=q[::8].tolist(),actual=truth[::8].tolist())
            results[k]=result
        btrue=np.array([((region==(region[i]+1)%4)&(np.argsort(ids.flatten())%4==place[i]%4))/4 for i in demo])
        history.append(dict(n=n,scores=results,b=bp[demo].tolist(),btrue=btrue.tolist(),
            upper=upper[first[demo]].tolist(),upperTrue=(btrue@np.eye(K)[first]).tolist(),
            flat=comp[demo].tolist(),flatTrue=(btrue@((place[None,:]==(place[:,None]+1)%16)/4)).tolist()))
    return dict(seed=seed,lower=quality(first,place),images=[f'{v:016b}' for v in images],test=demo.tolist(),
        code=first.tolist(),a=ap[demo].tolist(),atrue=((place[None,:]==(place[demo,None]+1)%16)/4).tolist(),history=history)
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(s) for s in range(300,320)],indent=2)+'\n')
