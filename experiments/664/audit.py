import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.664.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
def check(r):
    k=r['k'];H=np.load(m.here/'scores.npy')[k];cost=[]
    for d,w in enumerate([24,96]):
        X,Y,end=m.world(k,w);v=r['data'][d]
        eq(end,v['end']);assert np.all((np.diff(np.r_[0,end])>=128)&(np.diff(np.r_[0,end])<=160))
        if k<2:
            rr=np.random.default_rng([664,k,w]);a=rr.uniform(.12,.45,w//2);a[:4]=[.26,.33,.26,.33]
            q=rr.normal(size=(end[-1]*264,w//2,2))[:,:4].copy()
            s=q[:,:,0]+1j*q[:,:,1];s[1:]*=np.sqrt(1-.985**2)
            rot=.985*(np.cos(a[:4])+1j*np.sin(a[:4]))
            for t in range(1,len(s)):s[t]+=s[t-1]*rot
            ix=np.arange(end[-1])[:,None]*264+np.arange(256)
            for b in (0,1):
                point=b+2*(np.arange(len(ix))[:,None]>=end[2+2*b])
                for i,h in enumerate([2,8]):eq(Y[:,:,2*b+i],s.real[ix+h,point])
            assert np.all(ix[:-1,-1]+8<ix[1:,0])
        units=[m.Network(m.parameters(100+k,w),i) for i in range(6)]
        seen=[[],[]];prev=[None,None];worst=np.zeros(7)
        for t,(x,y) in enumerate(zip(X,Y)):
            j=np.searchsorted(end,t,side='right');b=[0,1,0,0,1,1,0][j]
            vals,p=zip(*(u.predict(x) for u in units));p=np.stack(p,1)
            c=np.argmax(p[:,:,1:3],axis=2)
            loss=np.max(y[:,1:3],axis=1)[:,None]-y[np.arange(256)[:,None],c+1]
            eq(np.vstack([np.mean((p[:,:,i:i+2]-y[:,None,i:i+2])**2,axis=(0,2)) for i in (0,2)]+[loss.mean(0)]),H[d,t])
            if t>=end[j]-32:worst[j]=max(worst[j],loss[:,0].max())
            for l,item in enumerate(v['samples']):
                if item['t']==t:
                    assert j==l//2 and t>=end[j]-32
                    i=item['j'];eq(item['x'],x[i]);eq(item['z'],[z[-1][i] for z in vals]);eq(item['p'],p[i]);eq(item['y'],y[i]);eq(item['choice'],c[i]);eq(item['lower'],vals[0][1][i])
                    if l%2: eq(loss[i,0],worst[j])
            truth=y[:,2*b:2*b+2];layers=units[0].layers+[units[0].readers[b]]
            if k<2:
                signals=[np.sign(truth-p[:,0,2*b:2*b+2])]
                for z in layers[:0:-1]:signals.insert(0,signals[0]@z.w.T/max(1,np.linalg.norm(z.w)**2))
                old=[z.w.copy() for z in layers]
            for i,u in enumerate(units):
                frozen=u.readers[1-b].w.copy()
                flags=u.adapt(vals[i],truth,p[:,i],b,i in [2,4] and j in [1,2,4,6] and t==end[j-1])
                assert flags==v['trace'][t][i] and np.array_equal(frozen,u.readers[1-b].w)
            if k<2:
                for l,(z,h,g) in enumerate(zip(layers,signals,old)):
                    eq((z.M+.1*np.eye(len(g)))@(z.w-g),.16*(vals[0][l].T@h@z.P)/256)
                    if l==2:continue
                    Q=np.linalg.svd(h,full_matrices=False)[2][:2]
                    switch=t>0 and np.linalg.norm(Q@prev[l].T)**2<1.5
                    assert switch==v['trace'][t][0][l]
                    if switch:
                        U=np.linalg.svd(np.vstack(seen[l][-8:]),full_matrices=False)[2][:2]
                        eq(z.P,np.eye(len(z.P))-U.T@U);seen[l]=[]
                    prev[l]=Q;seen[l].append(h)
        for j,item in enumerate(v['samples'][1::2]):
            eq(worst[j],max(item['y'][1:3])-item['y'][1+item['choice'][0]])
        a=[H[d,t-32:t].mean(0) for t in end]
        cost.extend([(a[3]+a[5][[1,0,2]])/2,*a,*[H[d,end[i]:end[i]+16].mean(0) for i in (1,3,5)]])
    eq(r['cost'],np.vstack(cost));eq(r['win'],np.vstack(cost)[:,0]<np.vstack(cost)[:,1])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([664,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

