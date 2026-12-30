import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.675.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
def check(r):
    k=r['k'];H=np.load(m.here/'scores.npy')[k];cost=[]
    for d,w in enumerate((24,64)):
        X,C,B,order,A,O,D,F=m.world(k,w);v=r['data'][d]
        eq(order,v['order'])
        pick=np.argmax(np.linalg.norm((B[:256].reshape(-1,12)-1.25).T@(O[:256]*A[:256,:,None]).reshape(-1,6),axis=1))
        assert pick==v['pick']
        net=m.System(k+500,w);history=[];Y=[];fast=[];worst=0
        rng=np.random.default_rng([675,k,w,5])
        random=np.stack([np.isin(np.arange(8),rng.choice(8,2,replace=False)) for _ in range(32)]).ravel()
        G=np.random.default_rng([675,k,w,3]).normal(size=(64,6));G/=np.sqrt((G**2).sum(1))[:,None]
        for t,(x,c) in enumerate(zip(X,C)):
            y=c[np.arange(256)[:,None]+[2,8]*2,[0,0,1,1]]
            a,now,p,L=net.predict(x,t)
            short=np.c_[np.square(a[0][np.arange(4)[:,None]*64+[0,1]]).mean(1),np.ones(4)]
            bins=(np.c_[short@net.net.slow.w,a[3]][:,:,None]>=np.arange(1,10)/4).sum(2)
            b=np.c_[bins,np.r_[history[-1][0] if t else 0,bins[:3,0]]]
            history.extend(b)
            if t<512:
                net.update(t,x,a,y,B[t,:,pick,None],None)
                continue
            if t==512:
                old=np.array(history)[384*4:512*4]
                labels=B[384:512,:,pick].ravel()>1.25
                rate=np.zeros((3,10))
                for j in range(3):
                    for h in range(10):
                        ix=old[:,j]==h
                        hist=np.bincount(labels[ix].astype(int),minlength=2)+1
                        eq(hist,v['hist'][j][h]);rate[j,h]=hist[1]/hist.sum()
                obs=(A[384:512,:,None]*O[384:512]).reshape(-1,6)
                means=np.array([obs[labels==i].mean(0) for i in (0,1)]);eq(means,v['means'])
                total=np.bincount(labels.astype(int))+1;eq(total,v['total'])
                def scores(h):
                    p=rate[0,h[0]]
                    return [abs(p-rate[2,h[2]]),min(p,1-p)]
                past=np.array([scores(h) for h in old[-256:]])
            fast.append(((p[:,:2]-y[:,None])**2).reshape(256,2,2,2).mean((0,3)))
            for i,h in enumerate(b):
                j=(t-512)*4+i
                if j%8==0:remaining=[2,2]
                pct=[];ask=[]
                for k0,val in enumerate(scores(h)):
                    seq=np.sort(past[:,k0])
                    f=(np.searchsorted(seq,val)+np.searchsorted(seq,val,side='right'))/512
                    pct.append(f);take=remaining[k0]==8-j%8 or f>1-remaining[k0]/(8-j%8)
                    ask.append(take);remaining[k0]-=int(take)
                if j%8==7:assert remaining==[0,0]
                ask+=[random[j],ask[0],False,True];eq(v['ask'][j],ask)
                pr=np.array([rate[int(l),h[int(l)]] for l in ask])
                prior=rate[2,h[2]]
                x1=pr[3]*prior/total[1];x0=(1-pr[3])*(1-prior)/total[0];pr[3]=x1/(x1+x0)
                eq(v['trace'][j],np.r_[h,pct,pr])
                P=np.vstack([np.c_[1-pr,pr]@means,np.zeros(6)])
                act=np.where(P@G.T<0,-1,1);value=D[t,i]@G.T
                loss=2*abs(value)*(act!=np.sign(value))
                worst=max(worst,loss[0].max())
                eq(H[d,j,0],loss.mean(1));eq(H[d,j,1],((P-D[t,i])**2).mean(1))
                eq(H[d,j,2,:6],(pr-(B[t,i,pick]>1.25))**2);eq(H[d,j,3,:6],ask)
                for item in v['cases']:
                    if (t,i)!=(item['t'],item['i']):continue
                    g=item['g'];l=i*64+31
                    for key,val in dict(x=x[l],target=y[l],current=c[l],goal=G[g],future=x[[l+2,l+8]],bank=B[t,i],ar=short[i],ask=ask,bins=h,prob=pr,P=P,D=D[t,i],act=act[:,g],loss=loss[:,g]).items():eq(item[key],val)
                    for key,val in dict(z=a[0][l],a=a[2][i],slow=a[3][i,0],fast=p[l],now=now[l],truth=x[[l+2,l+8]]@net.net.sender.w).items():eq(item['io'][key],val)
                    eq(item['io']['latent'][0],L[0][l]);eq(item['io']['latent'][1],L[3][l])
        eq(worst,v['cases'][1]['loss'][0]);eq(np.mean(fast,0),v['fast'])
        f=F[:,:,0].ravel();change=f[-256:]!=f[-257:-1];eq(change,v['change'])
        for i,s in enumerate([np.ones(256,bool),change,~change]):
            assert s.sum()==v['count'][i];cost.extend(H[d,s].mean(0))
    eq(r['cost'],cost);eq(r['win'],np.array(cost)[:,0]<np.array(cost)[:,1])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([675,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

