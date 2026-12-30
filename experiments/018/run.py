"""Select among finite grouping proposals from prediction before each update."""
import importlib.util,json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('previous',here.parent/'017/run.py')
prev=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)
table,group,quality,norm=prev.table,prev.group,prev.quality,prev.norm

def run(seed):
    rng=np.random.default_rng(seed)
    imgs=rng.choice(65536,64,replace=False)
    ids=rng.permutation(64).reshape(16,4)
    place=np.argsort(ids.flatten())//4
    region=place//4
    swap=int(rng.integers(2))
    buttons=rng.permutation(np.repeat([0,1],1024))
    x=rng.integers(64,size=len(buttons))
    y=np.where(buttons==swap,ids[(place[x]+1)%16,rng.integers(4,size=len(x))],
               ids[4*((region[x]+1)%4)+rng.integers(4,size=len(x)),place[x]%4])
    observed=[(x[buttons==b],y[buttons==b]) for b in range(2)]
    places=np.array([rng.permutation(4)+4*i for i in range(4)])
    train=ids[places[:,:2]].flatten()
    test=ids[places[:,2:]].flatten()
    assert not set(place[train])&set(place[test])
    demo=test[::8]
    dest=rng.permutation(4)[region]
    cx=rng.choice(train,1024)
    cy=ids.reshape(4,16)[dest[cx],rng.integers(16,size=len(cx))]
    actual=(region[None,:]==dest[test,None])/16
    A=(place[None,:]==((place[:,None]+1)%16))/4
    B=((region[None,:]==((region[:,None]+1)%4))&((np.argsort(ids.flatten())%4)[None,:]==place[:,None]%4))/4
    true=[A,B][::(-1 if swap else 1)]
    p=[table(i,j,64) for i,j in observed]
    codes={}
    examples={}
    def save(k,inp,prob,truth):
        examples[k]=dict(input=inp.tolist(),output=prob.tolist(),actual=truth.tolist())
    for i,label in enumerate(['X','Y']):
        c=group(p[i])
        z,w=observed[1-i]
        K=len(set(c))
        second=table(c[z],c[w],K)
        codes['two'+label]=group(second)[c]
        codes['flat'+label]=group(norm(p[i]@p[1-i]))
        codes[label]=c
        save(label,demo,p[i][demo],true[i][demo])
        save('two'+label,c[demo],second[c[demo]],true[1-i][demo]@np.eye(K)[c])
        save('flat'+label,demo,norm(p[i]@p[1-i])[demo],(true[i]@true[1-i])[demo])
    codes['pool']=np.zeros(64,dtype=int)
    names=['twoX','twoY','flatX','flatY','X','Y','pool']
    hist={k:np.full((len(set(c)),64),.5) for k,c in codes.items()}
    loss=dict.fromkeys(names,0.)
    informed=names[swap]
    history=[]
    for n,(a,b) in enumerate(zip(cx,cy),1):
        for k in names:
            row=hist[k][codes[k][a]]
            loss[k]-=np.log(row[b]/row.sum())
            row[b]+=1
        if n not in [64,256,1024]:continue
        scores={}
        for k in names:
            c=codes[k]
            q=norm(hist[k][c[test]])
            scores[k]=dict(**quality(c,region),loss=loss[k]/n,error=np.abs(q-actual).sum(1).mean()/2,
                     output=q[::8].tolist(),keys=c[demo].tolist())
        selection={k:min(v,key=loss.get) for k,v in [('recursive',names[:2]),('flat',names[2:4]),('all',names)]}
        chosen=codes[selection['recursive']]
        ref=codes[informed]
        same=bool(np.array_equal(chosen[:,None]==chosen,ref[:,None]==ref))
        vals={k:scores[v]['error'] for k,v in selection.items()}
        history.append(dict(n=n,scores=scores,selection=selection,same=same,ties=[k for k in names if loss[k]==min(loss.values())],
            informed=scores[informed]['error'],fixed=scores['twoX']['error'],best=min(s['error'] for s in scores.values()),**vals))
    return dict(seed=seed,informed=informed,images=[f'{v:016b}' for v in imgs],test=demo.tolist(),examples=examples,
                actual=actual[::8].tolist(),history=history)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(320,340)],indent=2)+'\n')
