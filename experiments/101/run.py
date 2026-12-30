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
    rng=np.random.default_rng(seed)
    w=rng.permutation(9);pairs=[int((1<<a)+(1<<b)) for a,b in w[:6].reshape(3,2)]
    allx=np.arange(512)
    bits=lambda m:np.array([(int(x)&m).bit_count()%2 for x in allx])
    lamp=np.stack([bits(m) for m in pairs],1)
    state=lamp@np.array([1,2,4])
    alarm=np.stack([lamp[:,0]^lamp[:,1],bits(int((1<<w[0])+(1<<w[2])))],1)
    order=rng.permutation(512);test=order[:128];train=rng.choice(order[128:],608)
    assert not set(test)&set(train)
    low=[Learner(9) for _ in pairs]
    high=[[Learner(d) for d in (3,9,3)] for _ in range(2)]
    def message(x):
        p=[m.predict(x) for m in low]
        return sum((1<<j)*int(v[0]>.5) for j,v in enumerate(p)),p
    for t,x in enumerate(train):
        code,p=message(x)
        if t>=512:
            for h,row in enumerate(high):
                y=int(rng.random()<.1+.8*alarm[x,h])
                for m,v in zip(row,[code,x,state[x]]):m.update(v,y,m.predict(v)[2])
        for j,m in enumerate(low):m.update(x,int(rng.random()<.1+.8*lamp[x,j]),p[j][2])
    out=dict(seed=seed,pairs=pairs,detailInputs=[int(w[0]),int(w[2])],learned=[m.mask() for m in low],sample=[])
    codes=[]
    for x in test:
        c,p=message(x);codes.append(c)
        if len(codes)<=8:out['sample'].append(dict(board=int(x),forecast=[v[0] for v in p],lamp=lamp[x].tolist(),reading=(rng.random(3)<.1+.8*lamp[x]).astype(int).tolist(),code=c))
    out['accuracy']=float(np.mean(codes==state[test]))
    for h,(name,(rep,raw,given)) in enumerate(zip(['shared','detail'],high)):
        truth=.1+.8*alarm[test,h];y=rng.random(len(test))<truth
        a=np.array([rep.predict(v)[0] for v in codes])
        b,f=np.array([raw.predict(x)[:2] for x in test]).T
        g=np.array([given.predict(v)[0] for v in state[test]])
        use=bool(rep.bits.min()<raw.bits.min())
        z=dict(truth=truth[:8].tolist(),reading=y[:8].astype(int).tolist(),use=use,masks=[m.mask() for m in high[h]],models={})
        for k,v in dict(repeat=a,direct=b,full=f,combined=a if use else b,given=g).items():
            z['models'][k]=dict(error=((truth-v)**2).mean(),loss=-np.log2(np.where(y,v,1-v)).mean(),outputs=v[:8].tolist())
        out[name]=z
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(1980,2000)]))
