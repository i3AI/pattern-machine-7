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
    raw=sorted(range(512),key=int.bit_count)
    masks=raw+[j<<9 for j in sorted(range(8),key=int.bit_count)]+sorted([i+(j<<9) for i in raw if 1<=i.bit_count()<=3 for j in range(1,8)],key=int.bit_count)
    # Pack each table's settings into its own block of counters.
    features=[];offset=0
    for mask in masks:
        _,ids=np.unique((boards+(code<<9))&mask,return_inverse=True)
        features.append(ids+offset);offset+=int(ids.max())+1
    f=np.array(features).T
    for target in tasks[3:]:
        duplicate=any(np.all(v==target) or np.all(v!=target) for v in tasks[:3])
        def floor(c):
            p=np.bincount(c,weights=target)/np.maximum(1,np.bincount(c))
            return float(.64*np.mean((p[c]-target)**2))
        counts=np.full((2,offset),.5);bits=np.zeros(len(masks))
        for x in train[2048:]:
            y=int(r.random()<.1+.8*target[x]);p=counts[:,f[x]]
            bits-=np.log2(p[y]/p.sum(0));counts[y,f[x]]+=1
        d=int(bits[:512].argmin());u=512+int(bits[512:520].argmin())
        sel=dict(direct=d,repeat=u,pair=min([516,517,518],key=lambda i:bits[i]),either=int(bits[:520].argmin()),mixed=int(bits.argmin()))
        assert all(masks[i].bit_count()==2 for i in [516,517,518])
        truth=.1+.8*target[test];obs=r.random(128)<truth
        z=dict(duplicate=duplicate,floor=floor(ideal),actualFloor=floor(code),truth=truth[:4].tolist(),reading=obs[:4].astype(int).tolist(),models={})
        for k,j in sel.items():
            a,b=counts[:,f[test,j]];v=b/(a+b)
            z['models'][k]=dict(mask=masks[j],both=j>=520,error=((v-truth)**2).mean(),loss=-np.log2(np.where(obs,v,1-v)).mean(),outputs=v[:4].tolist())
        out['tasks'].append(z)
    for k in sel:out[k]=float(np.mean([t['models'][k]['error'] for t in out['tasks']]))
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(2040,2060)]))
