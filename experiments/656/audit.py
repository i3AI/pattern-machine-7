import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.656.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
def check(r):
    k=r['k'];x=m.stream(k);H=np.load(m.here/'scores.npy')[k]
    for i,(a,b) in enumerate(((224,288),(104,224),(289,307),(224,288),(224,288))):
        for d in range(2):
            z=np.concatenate([H[j,a:b].reshape(-1,8) for j in range(4) if (k+j)%2==d and (i<3 or j//2==i-3)])
            z=z[z[:,-1]>0];assert len(z)==[128,480,72,64,64][i]
            eq(z[:,:7].mean(0),r['cost'][2*i+d])
    for item in r['samples']:
        t=item['t'];d=item['d'];f=np.array(item['f']);p=np.array(item['plain'])
        eq(item['target'],x[t,d]);eq(f[0,:5],np.r_[1,x[t,1-d]])
        eq(f[0].reshape(5,5),np.outer(np.r_[1,item['msg']],np.r_[1,x[t,1-d]]))
        eq(f[1,5:21],x[t-4:t,1-d].flatten())
        if item['q'] is not None:
            eq(item['q'],np.r_[1,x[t-2:t,d].flatten(),x[t+1:t+3,d].flatten()])
            p=p[-1]+np.array(item['w'])*(p-p[-1])
        eq(item['pred'],p)
    # Capture all forecasts, check each map against direct accumulated Gram solves.
    original=m.Link
    def replay(x,verify):
        record=[]
        class Capture(original):
            def __init__(self):
                super().__init__();self.g=np.tile(np.eye(25),(6,1,1));self.h=np.zeros((6,25,4));self.n=0
            def predict(self,f,base,paired):
                pred,p,w=super().predict(f,base,paired)
                if verify and self.n%127==0:eq(p[:6],f@np.linalg.solve(self.g,self.h))
                record.append(pred.copy())
                return pred,p,w
            def add(self,f,p,y):
                super().add(f,p,y)
                if verify:
                    self.g+=f.transpose(0,2,1)@f;self.h+=f.transpose(0,2,1)@y;self.n+=1
        m.Link=Capture
        a,b=m.simulate(k,x);m.Link=original
        return a,b,np.stack(record)
    a,h,z=replay(x,True);eq(h,H);eq(a['trace'],r['trace'])
    for j in range(4):
        t=j*3072+2242;x[t:t+640,(k+j//2)%2]=7
    b,g,v=replay(x,False);eq(a['trace'],b['trace']);eq(z,v);eq(h[:,:224],g[:,:224]);eq(h[:,288:],g[:,288:])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([656,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

