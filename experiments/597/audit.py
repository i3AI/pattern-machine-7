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
for r in rows:
    k,c=r['seed'],r['c']
    X,Y,z,Q,P,dom,known,target,V=world(k,c)
    if c:
        raw,_,truth,early,y,*_=src.world(k)
        eq(Y[6:],early[:-6]);eq(z[18:]-target[:-18],y[:-18,:2]-truth[:16366,:2])
        eq(target[4096:12288],truth[4096:12288,:2]);eq(target[dom==0],raw[:16384,0,:2][dom==0])
    F=np.c_[np.ones(len(X)),X.reshape(len(X),48)]
    blocks=[[],[],[]];hist=np.zeros((4,*Y.shape));preds=[];last=0;earned=False
    fits=[None]*3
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
            H[test,h]=replay(X[a][:,[l,m]],Y[a+d,h],Q[h],X[test][:,[l,m]])[0]
        def late(path,val):
            d=[2,18][path%2]
            a=keep(idx[:-512] if val else idx,d,limit,False)
            v=keep(idx[-512:],d,limit,False) if val else test
            p=replay(H[a],z[a+d],Q[2],H[v])[0] if path>=2 else F[v]@solve(F[a],z[a+d])
            return np.mean((p-z[v+d])**2) if val else p
        if j<3:
            best=np.argmin([late(i,True) for i in range(4)]);assert best==log['paths'][j]
        else:best=3 if dom[t] else int(c)
        return late(best,False)
    for b,log in enumerate(r['log']):
        t=b*512;test=np.arange(t,t+512);out=np.zeros((4,512,2))
        for j in range(3):
            if len(blocks[j])>=2:
                if blocks[j][-1]==b-1:
                    fits[j]=(np.concatenate([np.arange(a*512,a*512+512) for a in blocks[j]]),t)
                out[j]=compute(*fits[j],j,test)
        same=np.where(dom[:t]==dom[t])[0][-12288:]
        if len(same)>=1024:out[3]=compute(same,t,3,test)
        ready=[j for j in range(2) if len(blocks[j])>=2]
        def risk(j,n):
            d=[2,18][log['paths'][j]%2]
            return np.nanmean((out[j,18-d:n-d]-z[t+18:t+n])**2)
        for j in ready:
            eq(risk(j,128),log['before'][j]);eq(risk(j,512),log['risk'][j])
        inp=min(ready,key=lambda j:np.linalg.norm(np.abs(X[t])-np.mean(np.abs(X[fits[j][0]]),0))) if ready else 0
        win=min(ready,key=lambda j:risk(j,128)) if ready else 0
        last=last if last in ready else 0
        assert [inp,win,last]==[log['inp'],log['winner'],log['last']]
        def mix(i):return np.vstack([out[i,:128],out[win,128:]])
        p=np.stack([mix(inp),out[inp],mix(last),out[last],out[2],out[3],out[3]*0],1)
        preds.append(p)
        base=np.nanmean(z[t+18:t+512]**2);eq(base,log['baseline'])
        if len(ready)==2:last=min(ready,key=lambda j:risk(j,512))
        elif blocks[1]:last=1
        elif ready:
            last=int(earned and risk(0,512)>base);earned=earned or risk(0,512)<base
        assert last==log['assign']
        for j in [last,2]:blocks[j]=(blocks[j]+[b])[-24:]
        for e in r['samples']:
            i=e['t']
            if i in test:
                eq(e['issued'],out[:2,i-t]);eq(e['messages'],hist[:,i]);eq(e['out'],p[i-t]);eq(e['target'],target[i]);eq(e['v'],V[i]);eq(e['x'],X[i])
    preds=np.vstack(preds)
    picks=np.einsum('bmd,bvd->bmv',preds,V).argmax(2)
    reward=(V*target[:,None]).sum(2)
    loss=np.stack([np.mean((preds-target[:,None])**2,2),reward.max(1)[:,None]-reward[np.arange(len(V))[:,None],picks]],1)
    eq(loss.reshape(-1,128,2,7).mean(1),r['loss'])
    eq(np.vstack([loss[a:b].mean(0) for a,b in windows(c)]),r['cost'])
    print(c,k,flush=True)
draws=np.random.default_rng([597,2]).integers(0,12,(50000,12))
for i in range(2):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),stats[i]['cost'])
    for j,ref in enumerate([0,5,3]):
        diff=a-a[:,:,[ref]]
        for m in range(10):
            z=diff[:,m];l,h=np.quantile(z[draws].mean(1),[.025,.975],axis=0)
            eq(np.column_stack([z.mean(0),l,h,(z>0).sum(0),z.min(0),z.argmin(0)]),stats[i]['effects'][j][m])
print('all verified')
