import sys,importlib,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.641.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-9)
def bayes(X,y,p,q):
    def one(mu,v):
        L=.01*np.eye(len(X))+v*(X@X.T)
        e=y-X@mu;d=np.linalg.solve(L,e)
        return mu+v*X.T@d,-.5*(np.linalg.slogdet(L)[1]+e@d)
    a,l=one(np.zeros(4),.25);b,h=one(p,.0025)
    w=1/(1+np.exp(np.clip(l-h+np.log((1-q)/q),-60,60)))
    return a,b,w,w*b+(1-w)*a
def auditrow(r):
    k=r['k'];Z=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    group,refs,rank,F,reset,W,X,Y=m.source(k)
    rng=np.random.default_rng([641,k,1]);samples={s['t']:s for s in r['samples']}
    from pm7.integrated.r639.anchors import Ties
    ties=Ties(256,refs);hist=[]
    for t in range(2560):
        I=rng.choice(256,8,replace=False);mask,idx,ok=ties.routing()
        valid=np.ones((3,256),bool);valid[0,I]=False
        changed=reset[t,group]
        eq(Z[t,:,25],(valid&changed).sum(1));eq(Z[t,:,16],(valid&~changed).sum(1))
        z=m.solve(mask.astype(float)@m.sufficient(X[t],Y[t]))
        if t in samples:
            s=samples[t];states=np.array(s['states']);p=np.array(s['p']);o=np.array(s['odds'])
            eq(s['I'],I);eq(s['changed'],changed);eq(states[7],z)
            eq(s['q'],X[[t,t+1,t+8]]);eq(s['target'],Y[[t,t+1,t+8]])
            for j in range(32):
                J=I[mask[j,I]]
                for l,h in enumerate([0,5,6]):
                    a,b,w,v=bayes(X[t,J],Y[t,J],p[l,j],o[l,j])
                    eq(w,s['w'][l][j]);eq(states[h,j],v)
                    if l==0:eq(states[1:5,j],[a,p[l,j],(p[l,j]+a)/2,.9*b+.1*a])
            forecast=np.array(s['pred']);eq(forecast[0],(states[:,idx]*X[t]).sum(2)*ok)
            for i,h in enumerate([1,8]):
                j=idx[s['j']];x=np.array(hist)[:,j];d=(191/192)**np.arange(t-h-1,-1,-1)
                D=np.sqrt(d/d.sum())[:,None]
                B=np.linalg.lstsq(np.vstack([x[:-h]*D,np.sqrt(.002)*np.eye(4)]),np.vstack([x[h:]*D,np.zeros((4,4))]),rcond=None)[0]
                eq(states[0,j]@B,s['upper'][i+1][j])
                eq(forecast[i+1,0],(np.array(s['upper'][i+1])[idx]*X[t+h]).sum(1)*ok)
            L=(forecast-Y[[t,t+1,t+8],None,:])**2
            eq((L*valid[:,None]).sum(2)/valid.sum(1)[:,None],Z[t,:,:8])
            eq((L*(valid&changed)[:,None]).sum(2),Z[t,:,17:25])
        hist.append(z);ties.update(X[t],Y[t])
    eq(Z[:,:,:8]*np.array([248,256,256])[None,:,None],Z[:,:,8:16]+Z[:,:,17:25])
    eq(m.aggregate(Z),r['cost'])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(auditrow,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([641,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

