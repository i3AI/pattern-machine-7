from run import *
def check(a,b):np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-9)
rows=json.loads((here/'results.json').read_text())
prior=json.loads((here.parent/'506/results.json').read_text())
def infer(z,msg,y,lag,times):
    valid=times[times>=lag]
    p=np.column_stack([np.ones(N),z])
    G=np.eye(9)+np.cumsum(p[valid-lag,:,None]*p[valid-lag,None,:],0)
    C=np.cumsum(p[valid-lag,:,None]*msg[valid,None,:],0)
    W=np.concatenate([np.zeros((1,9,8)),np.linalg.solve(G,C)])
    ix=np.zeros(N,int);ix[valid]=1
    for j in (0,len(valid)//2,-1):
        t=valid[j];n=np.searchsorted(valid,t,side='right')
        B=np.linalg.lstsq(np.vstack([p[valid[:n]-lag],np.eye(9)]),np.vstack([y[valid[:n]-lag],np.zeros((9,8))]),rcond=None)[0]
        check(B,W[n])
    return np.einsum('ti,tij->tj',p,W[ix.cumsum()])
for n,r in enumerate(rows):
    x,d,v,rand=world(n%24,n//24)
    for s in prior[n]['samples']:check(x[s['t']+1],s['x'])
    m=np.vstack([np.cumsum(d[:11],0)/np.arange(1,12)[:,None],np.lib.stride_tricks.sliding_window_view(d,12,axis=0).mean(2)])
    for j,ix in enumerate(r['times']):
        assert ix==prior[n]['sends'][[0,1,4,5][j]]
        ix=np.array(ix)
        z=np.zeros((N,8));mean=z.copy()
        for i,(a,b) in enumerate(zip(ix,np.r_[ix[1:],N])):
            z[a:b]=m[a]
        mean=np.vstack([np.zeros(8),m[ix].cumsum(0)/np.arange(1,1025)[:,None]])[np.searchsorted(ix,np.arange(N),side='right')]
        for h,lag in enumerate((12,44)):
            y=m[lag:N+lag]
            learned=infer(z,m,y,lag,ix)
            dense_pred=infer(z,m,y,lag,np.arange(N))
            out=np.stack([learned,z,mean,dense_pred],1)
            err=((out-y[:,None])**2).mean(2)
            for b,q in enumerate([n%2,1-n%2]):
                seg=err[q*8192:(q+1)*8192]
                for key,a in [('early',seg[:2048]),('late',seg[2048:])]:check(a.mean(0),r[key][b][j][h])
            valid=ix[ix>=lag]
            check([err[:N-lag,0].mean(),err[valid-lag,0].mean(),len(valid)],r['diag'][j][h])
            for s in r['samples']:
                i=s['t'];check(out[i],s['out'][j][h]);check(err[i],s['err'][j][h]);check(y[i],s['target'][h]);check(m[i],s['sender'])
                check(x[i],s['prev']);check(x[i+1],s['x']);check(d[i],s['sign'])
                assert s['last'][j]==max(ix[ix<=i],default=-1)
    if n%12==11:print(n,flush=True)
z=json.loads((here/'estimates.json').read_text())
idx=np.random.default_rng([507,2]).integers(0,24,(50000,24))
c=np.array([r['late'] for r in rows]).reshape(2,24,2,4,2,4)
check(c.mean(1),z['cost'])
s=c.mean((2,4))
for j in range(4):
    for h in range(4):
        g=100*(s[:,:,j,h]-s[:,:,0,0])/s[:,:,j,h]
        for b,d in enumerate([*g,g.mean(0)]):
            check([d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),(d>0).sum(),d.min(),d.argmin()],z['effects'][b][j][h])
print('checked real message timestamps, sparse and dense prefix fits, costs, selection diagnostics, examples and intervals')
