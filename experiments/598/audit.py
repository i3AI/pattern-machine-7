from run import *
rows=json.loads((here/'results.json').read_text());stats=json.loads((here/'estimates.json').read_text())
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-7)
def lift(x):
    u,v=x[...,0,:],x[...,1,:]
    return np.concatenate([u,v,np.einsum('...i,...j->...ij',u,v).reshape(u.shape[:-1]+(u.shape[-1]**2,))],-1)
def solve(a,b):return np.linalg.solve(a.T@a+1.1*np.eye(a.shape[1]),a.T@b)
def replay(x,y,R,test,mode=0):
    comp=[];train=[]
    for j in range(2):
        if mode in [1,3]:P=np.eye(12)[:,:12 if mode==1 else 4]
        else:
            b=x[:,1-j]@R[1-j]
            if mode==2:b=np.roll(b,1,axis=0);b[0]=0
            target=np.einsum('bi,bj->bij',y,b).reshape(len(x),-1)
            P=np.linalg.svd(solve(x[:,j],target),full_matrices=False)[0][:,:4]
        comp.append(test[:,j]@P);train.append(x[-512:,j]@P)
    h=np.stack(comp,axis=1)
    return lift(h)@solve(lift(np.stack(train,axis=1)),y[-512:]),h
from itertools import combinations
pairs=list(combinations(range(4),2))
for k,r in enumerate(rows):
    it=world(k);Q,P,e,f=next(it)
    X=np.zeros((N,4,12));F=np.ones((N,49));Y=np.zeros((N+6,2,12));z=np.zeros((N+18,2))
    pred=np.array(r['pred']);picked=np.array(r['chosen']);route=np.array(r['route'])
    hist=np.zeros((3,N,2,12));blocks=[[],[],[]];fits=[None]*3;last=0;earned=False
    L=[];lags=np.zeros((N,2),int)
    def keep(u,d,limit,near):
        a=u[u+d<=limit]
        return a[np.isfinite((Y[:,0,0] if near else z[:,0])[a+d])]
    def compute(idx,limit,j,test,mode=None):
        H=hist[j]
        if j<3:
            opts=log['opts'][j]
            if k==0 and (j==2 or idx[-1]+1==t):
                costs=[]
                for l,h in pairs:
                    B=np.einsum('bi,bj->bij',X[:,l]@P[l],X[:,h]@P[h]).reshape(len(X),64)
                    A=np.c_[np.ones(len(X)),X[:,l],X[:,h],B]
                    for d in (1,6):
                        a=keep(idx[:-512],d,limit,True);v=keep(idx[-512:],d,limit,True)
                        cost=(A[v]@solve(A[a],Y[a+d].reshape(-1,24))).reshape(-1,2,12)-Y[v+d]
                        costs.append((cost**2).mean((0,2)))
                eq(opts,np.argmin(costs,0))
        else:opts=[2*i+int(c or dom[t]) for i in known]
        for h,o in enumerate(opts):
            d=[1,6][o%2];a=keep(idx,d,limit,True);l,m=pairs[o//2]
            emitted[:,h]=replay(X[a][:,[l,m]],Y[a+d,h],Q[h],menu[:,[l,m]])[0]
        def late(path,val):
            d=[2,18][path%2]
            a=keep(idx[:-512] if val else idx,d,limit,False)
            v=keep(idx[-512:],d,limit,False) if val else test
            p=replay(H[a],z[a+d],Q[2],H[v] if val else emitted)[0] if path>=2 else (F[v] if val else raw)@solve(F[a],z[a+d])
            return np.mean((p-z[v+d])**2) if val else p
        if j<3:
            best=np.argmin([late(i,True) for i in range(4)]);assert best==log['paths'][j]
        else:best=3 if dom[t] else int(c)
        return late(best,False)
    for b,(menu,near,truth,goals,ctx) in enumerate(it):
        log=r['log'][b];t=b*512;idx=np.arange(t,t+512);m=len(menu)//512
        raw=np.c_[np.ones(len(menu)),menu.reshape(len(menu),48)]
        a=np.arange(512)*m+picked[idx]
        out=np.zeros((512,3,m,2));msgs=[]
        for j in range(3):
            emitted=np.zeros((len(menu),2,12))
            if len(blocks[j])>=2:
                if blocks[j][-1]==b-1:fits[j]=(np.concatenate([np.arange(w*512,w*512+512) for w in blocks[j]]),t)
                out[:,j]=compute(*fits[j],j,idx).reshape(512,m,2)
                hist[j,idx]=emitted[a]
                if j<2:lags[idx,j]=[2,18][log['paths'][j]%2]
            msgs.append(emitted.reshape(512,m,2,12))
        X[idx]=menu[a];F[idx]=raw[a];Y[idx+6]=near[a]+e[idx];z[idx+18]=truth[a]+f[idx,:2]
        eq(pred[idx],out[np.arange(512),:2,picked[idx]])
        ready=[j for j in range(2) if fits[j] is not None]
        entry=last if last in ready else 0;assert entry==log['entry']
        if len(ready)==2:
            d=lags[t]
            arrivals=np.arange(18,t+512)
            source=arrivals[:,None]-d
            valid=(lags[source,[0,1]]==d).all(1)
            err=np.mean((pred[source,[0,1]]-z[arrivals,None])**2,axis=2)[valid]
            count=np.searchsorted(arrivals[valid],idx,side='right')
            cum=np.vstack([np.zeros(2),np.cumsum(err,0)])
            chosen=(cum[count]-cum[np.maximum(0,count-110)]).argmin(1)
            chosen[count==0]=entry
            eq(chosen,route[idx])
        else:eq(route[idx],np.zeros(512))
        q=np.arange(t+18,t+512);base=np.mean(z[q]**2)
        risk=[np.mean((pred[q-lags[t,j],j]-z[q])**2) for j in ready]
        eq(log['scores'],risk);eq(log['base'],base)
        if len(ready)==2:last=int(np.argmin(risk))
        elif blocks[1]:last=1
        elif ready:
            last=int(earned and risk[0]>base);earned=earned or risk[0]<base
        assert last==log['assigned']
        for j in (last,2):blocks[j]=(blocks[j]+[b])[-24:]
        if m==1:continue
        rows0=np.arange(512)
        pp=np.stack([out[rows0,route[idx]],out[:,entry],out[:,2],out[rows0,ctx] if len(ready)==2 else out[:,0]],1)
        y=truth.reshape(512,16,2);dist=np.mean((y-goals[:,None])**2,2)
        ids=np.c_[np.linalg.norm(pp-goals[:,None,None],axis=3).argmin(2),np.zeros(512,int),dist.argmin(1)]
        eq(ids[:,0],picked[idx]);reg=dist[rows0[:,None],ids]-dist.min(1)[:,None]
        L.extend(np.c_[reg,np.mean((pp-y[:,None])**2,(2,3))])
        for sample in r['samples']:
            i=sample['t']-t
            if 0<=i<512:
                for key,val in dict(actual=y[i],goal=goals[i],x=menu[16*i:16*i+16],preds=pp[i],choices=ids[i],circuits=out[i],regret=reg[i]).items():eq(sample[key],val)
                eq(np.array(sample['messages']),np.stack(msgs)[:,i])
    eq(np.array(L).reshape(-1,16,10).mean(1),r['loss'])
    eq(np.stack([np.mean(L[l-1024:u-1024],0) for l,u in windows]),r['cost'])
    print(k,flush=True)
draws=np.random.default_rng([598,2]).integers(0,12,(50000,12))
for i in range(1):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),stats[i]['cost'])
    for j,ref in enumerate([0,3,2]):
        diff=a-a[:,:,[ref]]
        for m in range(8):
            z=diff[:,m];l,h=np.quantile(z[draws].mean(1),[.025,.975],axis=0)
            eq(np.column_stack([z.mean(0),l,h,(z>0).sum(0),z.min(0),z.argmin(0)]),stats[i]['effects'][j][m])
print('all verified')
