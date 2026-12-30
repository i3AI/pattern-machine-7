import numpy as np,json
from pathlib import Path
class Learner:
    def __init__(self,d):
        self.m=np.array(sorted(range(2**d),key=int.bit_count))
        self.i=np.arange(len(self.m))
        self.c=np.full((2,len(self.m),len(self.m)),.5)
        self.bits=np.zeros(len(self.m))
    def predict(self,x):
        j=self.bits.argmin();a,b=self.c[:,self.i,self.m&x]
        p=b/(a+b)
        return p[j],p[-1],p
    def update(self,x,y,p):
        self.bits-=np.log2(p if y else 1-p)
        self.c[y,self.i,self.m&x]+=1
    def mask(self):return int(self.m[self.bits.argmin()])
def run(seed):
    r=np.random.default_rng(seed)
    w=r.permutation(9).reshape(3,3)
    boards=np.arange(512);states=[]
    for inputs in w:
        while True:
            table=r.permutation([0]*4+[1]*4);idx=np.arange(8)
            if all(np.any(table!=table[idx^i]) for i in (1,2,4)) and not all(np.all(table!=table[idx^i]) for i in (1,2,4)):break
        states.append(table[sum(((boards>>v)&1)<<j for j,v in enumerate(inputs))])
    rules=[i for i in range(16) if i not in [0,15,10,5,12,3]]
    tasks=[]
    for _ in range(11):
        i,j=r.choice(3,2,replace=False)
        tasks.append((int(r.choice(rules))>>(states[i]+2*states[j]))&1)
    order=r.permutation(512);test=order[:128];train=r.choice(order[128:],2144)
    low=[Learner(9) for _ in range(3)]
    for x in train[:2048]:
        for h,m in enumerate(low):
            p=m.predict(x)[2];m.update(x,int(r.random()<.1+.8*tasks[h][x]),p)
    probs=np.array([[m.predict(x)[0] for m in low] for x in boards]);code=(probs>.5)@np.array([1,2,4])
    ideal=np.stack(tasks[:3],1)@np.array([1,2,4])
    out=dict(seed=seed,accuracy=float((code[test]==ideal[test]).mean()),oldMasks=[m.mask() for m in low],sample=[dict(board=int(x),forecast=probs[x].tolist(),state=[int(v[x]) for v in tasks[:3]],reading=[int(r.random()<.1+.8*v[x]) for v in tasks[:3]],code=int(code[x])) for x in test[:4]],tasks=[])

    def profile(offsets):return np.stack([(code[boards^j]>>k)&1 for j in [0,*offsets] for k in range(3)],1)
    features=dict(flip=profile(1<<np.arange(9)),current=profile([]),raw=(boards[:,None]>>np.arange(9))&1)
    from itertools import combinations
    pairs=list(combinations(range(9),2))
    full=features['flip'].reshape(512,10,3)
    left,right=np.triu_indices(256,1)
    delta=(full[train[left]]!=full[train[right]]).sum(2)
    scores=[np.mean((delta[:,[0,i+1,j+1]].sum(1)/9-delta.sum(1)/30)**2) for i,j in pairs]
    choice=int(np.argmin(scores))
    out['pairs']=pairs;out['choice']=choice
    for h,(i,j) in enumerate(pairs):
        features[str(h)]=full[:,[0,i+1,j+1]].reshape(512,9)
    bins=np.digitize(full[:,1:].sum(1),[3,5,7])
    features['pool']=np.concatenate([full[:,0],bins>>1,bins&1],1)
    features['select']=features[str(choice)]
    assert all(len(v)==512 for v in features.values())
    src=train[2048:]
    weights={};ids={}
    for k,v in features.items():
        ids[k]=np.unique(v,axis=0,return_inverse=True)[1]
        d=(v[test,None]!=v[src][None]).sum(2)
        threshold=np.partition(d,11,axis=1)[:,11,None]
        w=(d<threshold).astype(float)
        w+=(d==threshold)*(12-w.sum(1,keepdims=True))/(d==threshold).sum(1,keepdims=True)
        assert np.allclose(w.sum(1),12)
        weights[k]=w
        for j,sample in enumerate(out['sample']):sample[k]=v[test[j]].tolist()
    out['unique']={k:len(set(v)) for k,v in ids.items()}
    for target in tasks[3:]:
        duplicate=any(np.all(v==target) or np.all(v!=target) for v in tasks[:3])
        def floor(c):
            p=np.bincount(c,weights=target)/np.maximum(1,np.bincount(c))
            return float(.64*np.mean((p[c]-target)**2))
        y=(r.random(96)<.1+.8*target[src]).astype(int)
        truth=.1+.8*target[test];obs=r.random(128)<truth
        z=dict(duplicate=duplicate,floor=floor(ideal),truth=truth[:4].tolist(),reading=obs[:4].astype(int).tolist(),models={})
        def record(k,v,f,mask=None):
            z['models'][k]=dict(mask=mask,floor=f,error=((v-truth)**2).mean(),loss=-np.log2(np.where(obs,v,1-v)).mean(),outputs=v[:4].tolist())
        for k,w in weights.items():
            record(k,(w@y+.5)/13,floor(ids[k]))
        z['options']=[z['models'].pop(str(j)) for j in range(36)]
        z['models']['random']={f:float(np.mean([m[f] for m in z['options']])) for f in ['floor','error','loss']}
        assert z['models']['select']==z['options'][choice]
        out['tasks'].append(z)
    for k in z['models']:out[k]=float(np.mean([t['models'][k]['error'] for t in out['tasks']]))
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(2080,2100)]))
