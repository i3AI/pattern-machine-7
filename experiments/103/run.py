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
    a,b,c=states;old=np.stack([a^b,b^c],1);ideal=old@np.array([1,2])
    assert np.array_equal(old[:,0]^old[:,1],a^c)
    order=r.permutation(512);test=order[:128];train=r.choice(order[128:],2144)
    low=[Learner(9),Learner(9)]
    for x in train[:2048]:
        for h,m in enumerate(low):
            p=m.predict(x)[2];m.update(x,int(r.random()<.1+.8*old[x,h]),p)
    probs=np.array([[m.predict(x)[0] for m in low] for x in boards]);code=(probs>.5)@np.array([1,2])
    diff=np.array([0,1,1,0]);parity=np.array([i.bit_count()%2 for i in range(512)])
    masks=np.arange(1,512);features=parity[boards[:,None]&masks]
    out=dict(seed=seed,oldAccuracy=float((code[test]==ideal[test]).mean()),oldMasks=[m.mask() for m in low],sample=[dict(board=int(x),forecast=probs[x].tolist(),state=old[x].tolist(),reading=(r.random(2)<.1+.8*old[x]).astype(int).tolist(),code=int(code[x])) for x in test[:6]])
    for key,target in [('transfer',a^c),('detail',((boards>>w[0,0])^(boards>>w[2,0]))&1)]:
        inputs=dict(repeat=code,direct=boards,fixed=diff[code],given=ideal)
        learners={k:Learner(d) for k,d in zip(inputs,[2,9,1,2])}
        counts=np.full((2,511,2),.5);bits=np.zeros(511);idx=np.arange(511)
        for x in train[2048:]:
            y=int(r.random()<.1+.8*target[x])
            for k,m in learners.items():
                v=inputs[k][x];m.update(v,y,m.predict(v)[2])
            p=counts[:,idx,features[x]]
            bits-=np.log2(p[y]/p.sum(0));counts[y,idx,features[x]]+=1
        j=bits.argmin()
        pred={k:np.array([m.predict(inputs[k][x])[0] for x in test]) for k,m in learners.items()}
        path='repeat' if learners['repeat'].bits.min()<learners['direct'].bits.min() else 'direct'
        pred['combined']=pred[path]
        p=counts[:,j,:];pred['parity']=(p[1]/p.sum(0))[features[test,j]]
        truth=.1+.8*target[test];obs=r.random(len(test))<truth
        z=dict(truth=truth[:6].tolist(),reading=obs[:6].astype(int).tolist(),path=path,masks={k:m.mask() for k,m in learners.items()},parity=int(j+1),models={})
        for k,v in pred.items():
            z['models'][k]=dict(error=((truth-v)**2).mean(),loss=-np.log2(np.where(obs,v,1-v)).mean(),outputs=v[:6].tolist())
        out[key]=z
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(2020,2040)]))
