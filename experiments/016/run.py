"""Learn groups from shared transition distributions before a second action."""
import json
from pathlib import Path
import numpy as np

def run(seed):
    rng=np.random.default_rng(seed)
    images=rng.choice(65536,32,replace=False)
    place=rng.permutation(32)//4
    members=np.array([np.flatnonzero(place==p) for p in range(8)])
    # Randomize the holdout within each place, independent of pixel values.
    for m in members:rng.shuffle(m)
    train,test=members[:,:2].flatten(),members[:,2:].flatten()
    assert set(place[test])==set(range(8)) and not set(train)&set(test)
    x=rng.integers(32,size=1024)
    y=members[(place[x]+1)%8,rng.integers(4,size=len(x))]
    count=np.zeros((32,32))
    np.add.at(count,(x,y),1)
    prob=count/np.maximum(count.sum(1,keepdims=True),1)
    sim=np.minimum(prob[:,None],prob[None,:]).sum(2)
    code=np.arange(32)
    for i,j in zip(*np.where(sim>=.5)):
        code[code==code[j]]=code[i]
    same=code[:,None]==code
    truth=place[:,None]==place
    mask=np.triu(np.ones_like(same),1)
    tp=(same&truth&mask).sum()
    bits=np.unpackbits(images.astype('>u2').view('uint8')).reshape(32,16)
    dist=(bits[:,None]!=bits).sum(2)
    groups=dict(group=code,random=rng.permutation(32)//4,ideal=place,raw=np.arange(32))
    dest=rng.permutation(8)[place]
    stream=rng.choice(train,512)
    variants=rng.integers(4,size=512)
    report={}
    for task,goal in [('shared',dest),('shuffled',rng.permutation(dest))]:
        history=[]
        for n in [32,128,512]:
            inputs=stream[:n]
            outputs=members[goal[inputs],variants[:n]]
            keys=np.unique(inputs)
            actual=(place[None,:]==goal[test,None])/4
            scores={}
            for name in [*groups,'pixels','neighbor']:
                c=groups.get(name,groups['raw'])
                hist=np.zeros((32,32))
                np.add.at(hist,(c[inputs],outputs),1)
                idx=c[test]
                if name=='pixels':idx=keys[dist[test][:,keys].argmin(1)]
                if name=='neighbor':idx=keys[sim[test][:,keys].argmax(1)]
                h=hist[idx]
                h[h.sum(1)==0]=hist.sum(0)
                q=h/h.sum(1,keepdims=True)
                scores[name]=dict(error=np.abs(q-actual).sum(1).mean()/2,
                    acc=(place[q.argmax(1)]==goal[test]).mean(),output=q[:4].tolist(),input=idx[:4].tolist())
            history.append(dict(n=n,actual=actual[:4].tolist(),scores=scores))
        report[task]=history
    return dict(seed=seed,images=[f'{p:016b}' for p in images],test=test[:4].tolist(),code=code.tolist(),
        source=prob[test[:4]].tolist(),target=((place[None,:]==((place[test[:4]]+1)%8)[:,None])/4).tolist(),
        precision=float(tp/max(1,(same&mask).sum())),recall=float(tp/(truth&mask).sum()),groups=len(set(code)),**report)

if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(280,300)],indent=2)+'\n')
