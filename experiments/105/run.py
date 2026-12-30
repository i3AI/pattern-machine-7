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
    masks=r.choice([j for j in range(1,512) if j.bit_count()>1],9,replace=False)
    out['randomMasks']=masks.tolist()
    def profile(offsets):return np.stack([(code[boards^j]>>k)&1 for j in [0,*offsets] for k in range(3)],1)
    features=dict(flip=profile(1<<np.arange(9)),random=profile(masks),current=profile([]),raw=(boards[:,None]>>np.arange(9))&1)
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
        for k,values,n in [('direct',boards,9),('repeat',code,3)]:
            m=Learner(n)
            for v,label in zip(values[src],y):m.update(v,label,m.predict(v)[2])
            record(k,np.array([m.predict(v)[0] for v in values[test]]),floor(values&m.mask()),m.mask())
        out['tasks'].append(z)
    for k in z['models']:out[k]=float(np.mean([t['models'][k]['error'] for t in out['tasks']]))
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(2060,2080)]))
