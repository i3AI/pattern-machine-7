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
from itertools import combinations
def run(seed):
    r=np.random.default_rng(seed);w=r.permutation(9);order=r.permutation(6)
    masks=np.array([(1<<i)+(1<<j) for i,j in w[:6].reshape(3,2)]+[1<<i for i in w[6:]])[order]
    lamps=np.array([[(x&int(m)).bit_count()%2 for m in masks] for x in range(512)])
    ix=order.argsort()
    targets=[sorted([int(ix[0]),int(ix[j])]) for j in (1,2)]
    truth=np.stack([lamps[:,i]^lamps[:,j] for i,j in targets],1)
    noise=np.where(order<3,.1,.02)
    orderx=r.permutation(512);test=orderx[:128];train=r.choice(orderx[128:],608)
    assert not set(test)&set(train)
    low=[Learner(9) for _ in range(6)]
    def predict(x):
        p=[m.predict(x) for m in low]
        return sum(int(v[0]>.5)<<j for j,v in enumerate(p)),p
    messages=[];alarms=[]
    for t,x in enumerate(train):
        code,p=predict(x)
        if t>=512:
            messages.append(code);alarms.append((r.random(2)<.1+.8*truth[x]).astype(int))
        for j,m in enumerate(low):
            m.update(x,int(r.random()<noise[j]+(1-2*noise[j])*lamps[x,j]),p[j][2])
    examples=[];codes=[]
    for x in test:
        c,p=predict(x);codes.append(c)
        if len(codes)<=6:examples.append(dict(board=int(x),forecast=[v[0] for v in p],code=c,truth=lamps[x].tolist(),reading=(r.random(6)<noise+(1-2*noise)*lamps[x]).astype(int).tolist()))
    out=dict(seed=seed,wiring=masks.tolist(),sample=examples,learned=[m.mask() for m in low])
    pairs=list(combinations(range(6),2));pm=[(1<<i)+(1<<j) for i,j in pairs]
    easy=tuple(sorted(np.argsort([m.bits.min() for m in low],kind='stable')[:2].tolist()))
    for h,key in enumerate(['A','B']):
        model=Learner(6);model.m=np.array([1<<j for j in range(6)]+pm);model.i=np.arange(len(model.m));model.bits=np.zeros(len(model.m));raw=Learner(9)
        for x,c,a in zip(train[512:],messages,alarms):
            for m,v in [(model,c),(raw,x)]:m.update(v,a[h],m.predict(v)[2])
        scores=dict(zip(model.m,model.bits))
        joint=min(pairs,key=lambda ij:scores[(1<<ij[0])+(1<<ij[1])])
        if h==0:carry=joint
        single=tuple(sorted(sorted(range(6),key=lambda j:scores[1<<j])[:2]))
        selected=dict(joint=joint,single=single,easy=easy,random=pairs[0],intended=tuple(targets[h]),carry=carry)
        prob=.1+.8*truth[test,h];y=r.random(128)<prob
        z=dict(target=targets[h],truth=prob[:6].tolist(),reading=y[:6].astype(int).tolist(),raw=raw.mask(),models={})
        def record(k,v,sel):
            z['models'][k]=dict(selected=sel,outputs=v[:6].tolist(),error=((v-prob)**2).mean(),loss=-np.log2(np.where(y,v,1-v)).mean())
        for k,(i,j) in selected.items():
            mask=(1<<i)+(1<<j);pos=np.flatnonzero(model.m==mask)[0]
            a,b=model.c[:,pos,np.array(codes)&mask]
            record(k,b/(a+b),[i,j])
        record('direct',np.array([raw.predict(x)[0] for x in test]),None)
        out[key]=z
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(2000,2020)]))
