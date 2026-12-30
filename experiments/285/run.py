from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'284/run.py'))
update=base['update']
pairs=np.array([[1,0,3,2],[2,3,0,1],[3,2,1,0]])
def world(seed):
    rng=np.random.default_rng(seed);M,_,_=base['base']['base']['world'](rng)
    sensor=rng.permutation(16)[(M==np.arange(256)[:,None])@(1<<np.arange(4))]
    perm=rng.permutation(4);N=8192;L=32768
    a=rng.integers(4,size=N+L);x=np.empty(len(a)+1,int);x[0]=rng.integers(256)
    for i,c in enumerate(a):x[i+1]=M[x[i],perm[c]]
    return sensor[x],a,x,perm,N
def estimate(z,a):
    moved=np.zeros((16,4),bool);ix=z[1:]!=z[:-1]
    moved[z[:-1][ix],a[ix]]=True
    back=ix[:-1]&(z[:-2]==z[2:])
    scores=[int((p[a[:-1][back]]==a[1:][back]).sum()) for p in pairs]
    return moved,scores
def stack(a,move,p):
    state=0;parent=[-1];last=[-1];trie={};out=[]
    for c,ok in zip(a,move):
        out.append(state)
        if not ok:continue
        if last[state]==p[c]:state=parent[state]
        else:
            if (state,c) not in trie:
                trie[state,c]=len(last);last.append(c);parent.append(state)
            state=trie[state,c]
    return np.array(out)
def group(a,move,p):
    steps=np.zeros((4,2),int)
    for j,c in enumerate(np.where(p>np.arange(4))[0]):
        steps[c,j]=1;steps[p[c],j]=-1
    xy=(steps[a]*move[:,None]).cumsum(0)
    return np.unique(np.vstack(([0,0],xy[:-1])),axis=0,return_inverse=True)[1]
def count(x):
    n=np.bincount(x);return n@(n-1)//2
def run(seed):
    z,a,x,perm,N=world(seed)
    moved,scores=estimate(z[:N+1],a[:N]);i=np.argmax(scores);p=pairs[i]
    truth=np.argsort(perm)[perm^1]
    z=z[N:];a=a[N:];x=x[N:];b=len(a)//2;move=moved[z[:-1],a]
    readings=z[:-1];target=z[1:];index=b+np.arange(6)*2048
    prob,rows=update(np.full(len(a),1/16),a,target,b,True)
    raw=np.zeros(len(a),int)
    for j in range(3):
        raw[j:]+=(readings*4+a)[:len(a)-j]<<(6*j)
        k=raw.copy();k[:j]=-1
        prob,r=update(prob,k,target,b,True);rows+=r
    models={'three':dict(loss=-np.log2(prob[b:]).mean(),pred=prob[index],rows=rows[1])}
    for k,g in dict(stack=stack(a,move,p),sum=group(a,move,p),wrong=group(a,move,pairs[(i+1)%3]),place=x[:-1]).items():
        q,r=update(prob,4*g+a,target,b,True)
        joint=count(g[b:]*256+x[b:-1])
        models[k]=dict(loss=-np.log2(q[b:]).mean(),pred=q[index],rows=r[1],states=len(set(g)),precision=joint/max(1,count(g[b:])),recall=joint/count(x[b:-1]),ids=g[index])
    def passed(k):
        m=models[k]
        return models['three']['loss']-m['loss']>=.10 and m['loss']<=models['place']['loss']+.02 and min(m['precision'],m['recall'])>=.99
    return dict(seed=seed,scores=scores,pair=p,correct=truth,inverse=np.all(p==truth),motion=(move==(x[1:]!=x[:-1])).mean(),moveErrors=int((move!=(x[1:]!=x[:-1])).sum()),models=models,views=[z[t-2:t+1] for t in index],actions=[a[t-2:t+1] for t in index],target=target[index],sumPass=passed('sum'),stackPass=passed('stack'))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(28500,28520)],default=lambda x:x.tolist(),allow_nan=False))
