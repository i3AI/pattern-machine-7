import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.659.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
def check(r):
    k=r['k'];X,c,R,G=m.stream(k);H=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    a=np.array(r['trace']).reshape(4,1920,6)
    for j,x in enumerate(X):
        cmd=np.tile(c,(1920,1));c=np.roll(c,1);cmd[960:]=c
        step=np.take_along_axis(cmd,a[j],1)
        pos=np.cumsum(step,axis=0)-step
        eq(a[j,:640],np.tile(R[j,:640,None],(1,6)));eq(a[j,:,4],R[j])
        y=x[pos[:,:,None,None]+cmd[:,None,:,None]+np.arange(4),1]
        loss=((y-G[j,:,None,None,:])**2).mean(-1)
        paid=np.take_along_axis(loss,a[j,:,:,None],2)[:,:,0]
        eq(H[j,:,1],paid);eq(H[j,:,0],paid-loss.min(2))
        for s in r['samples'][j*12:j*12+12]:
            t=s['t'];eq(s['x'],x[pos[t,:,None]+np.arange(4),0]);eq(s['y'],y[t]);eq(s['goal'],G[j,t]);eq(s['cmd'],cmd[t])
            if t>=640:
                idx=[0,1,2,3,5]
                eq(a[j,t,idx],((np.array(s['p'])[idx]-G[j,t])**2).mean(-1).argmin(1))
            eq(np.array(s['raw'])[[2,5],:,4:],np.array(s['p'])[[2,5]])
    for i,row in enumerate(r['cost']):
        j=i//2%7;visits=[v for v in range(4) if (v+k)%2==i%2 and (j!=6 or v>=2)]
        u,v=[(0,640),(640,960),(960,1056),(1056,1600),(1600,1696),(1696,1920),(1056,1600)][j]
        eq(H[visits,u:v,i//14].reshape(-1,6).mean(0),row)
    # Refit selected motor predictors independently from valid chronological transitions.
    cls=m.Driver
    class Check(cls):
        def __init__(self):
            super().__init__();self.history=[[] for _ in range(6)];self.i=0
        def learn(self,x,a,y,b,hidden,t):
            for j in [0,1,2,3,5]:
                if hidden and j in (1,2):continue
                self.history[j].append((a[j],np.r_[1,x[j]],np.r_[y[j],b[j]]))
                self.history[j]=self.history[j][-192:]
            return super().learn(x,a,y,b,hidden,t)
        def solve(self):
            super().solve()
            if self.i%192 in [96,112,159,172]:
                for j in [0,1,2,3,5]:
                    for c in range(3):
                        x,y=zip(*[(x,y) for a,x,y in self.history[j] if a==c])
                        u=np.stack(x);eq(np.linalg.solve(u.T@u+np.eye(5),u.T@y),self.W[j,c])
            self.i+=1
    m.Driver=Check
    alt,h=m.simulate(k,True);m.Driver=cls
    eq(alt['trace'],r['trace']);eq(alt['gaps'],r['gaps']);eq(h,H)
    for u,v in zip(alt['samples'],r['samples']):eq(u['p'],v['p'])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([659,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

