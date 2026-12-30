from run import *
def check(a,b):np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-9)
rows=json.loads((here/'results.json').read_text())
def verify(m,times,quota):
    assert len(set(times))==len(times)==quota
    present=np.isin(np.arange(len(m)),times)
    left=quota-np.r_[0,present.cumsum()[:-1]]
    remaining=len(m)-np.arange(len(m))
    last=np.vstack([np.zeros(8),m[times]])[present.cumsum()-present]
    diff=((m-last)**2).mean(1)
    lvl=np.log(.1)
    for s,d,l,n in zip(present,diff,left,remaining):
        assert s==((l>0) and (d>np.exp(lvl) or l==n))
        lvl=np.clip(lvl+.12*(int(s)-l/n),np.log(1e-7),np.log(10.))
    return np.vstack([np.zeros(8),m[times]])[present.cumsum()]
def middle(m,ids):
    z=verify(m,ids,1024)
    t=ids[ids>=12]
    F=np.column_stack([np.ones(N),z])
    G=np.cumsum(F[t-12,:,None]*F[t-12,None,:],0)+np.eye(9)
    C=np.cumsum(F[t-12,:,None]*m[t,None,:],0)
    weights=np.concatenate([np.zeros((1,9,8)),np.linalg.solve(G,C)])
    return np.einsum('ni,nij->nj',F,weights[np.searchsorted(t,np.arange(N),side='right')])
for f in range(2):
    held=[]
    for k,r in enumerate(rows[f*24:f*24+24]):
        m,v=world(k,f)
        t=np.array(r['first']);s=np.array(r['second'])
        p=middle(m[:N],t)
        assert set(s)<=set(t)
        verify(p[t],np.searchsorted(t,s),256)
        direct=verify(m[:N],np.array(r['direct']),256)
        last=np.maximum.accumulate(np.where(np.isin(np.arange(N),s),np.arange(N),-1))
        age=np.zeros((N,8));age[:,0]=np.where(last>=0,np.minimum(1,(np.arange(N)-last)/256),0)
        held.append([np.vstack([p,np.zeros(8)])[last],np.vstack([m[:N],np.zeros(8)])[last],direct,age])
        for sample in r['samples']:
            i=sample['t'];j=sample['last']
            check(p[i],sample['middle']);check(v[i],sample['local']);check(v[i+48],sample['y'])
            assert j==max(t[t<=i],default=-1)
            check(m[j] if j>=0 else np.zeros(8),sample['held'])
            check(m[j+12 if j>=0 else i+12],sample['mTarget'])
    for k,r in enumerate(rows[f*24:f*24+24]):
        m,v=world(k,f)
        for h,d in enumerate([*held[k],held[(k+2)%24][0],np.zeros((N,8))]):
            F=np.column_stack([np.ones(N),v[:N],d])
            Z=F.reshape(-1,16,17)
            G=np.cumsum(Z.transpose(0,2,1)@Z,0)
            C=np.cumsum(Z.transpose(0,2,1)@v[48:].reshape(-1,16,8),0)
            ix=np.arange(N//16-3)*16
            A=np.vstack([np.zeros((1,17,17)),G[:-4]])+F[ix,:,None]*F[ix,None,:]+np.eye(17)
            B=np.vstack([np.zeros((1,17,8)),C[:-4]])+F[ix,:,None]*v[ix+48,None,:]
            out=np.vstack([np.zeros((48,8)),(Z[3:]@np.linalg.solve(A,B)).reshape(-1,8)])
            err=((out-v[48:])**2).mean(1)
            for i,part in enumerate(err.reshape(2,8192)[::1 if k%2==0 else -1]):
                check(part[:2048].mean(),r['early'][i][h]);check(part[2048:].mean(),r['late'][i][h])
            for e in r['samples']:
                j=e['t'];check(out[j],e['out'][h]);check(err[j],e['err'][h]);check(d[j],e['remote'][h])
    print(f,flush=True)
z=json.loads((here/'estimates.json').read_text())
idx=np.random.default_rng([508,2]).integers(0,24,(50000,24))
c=np.array([r['late'] for r in rows]).reshape(2,24,2,6)
check(c.mean(1),z['cost']);s=c.mean(2)
for j in range(6):
    g=100*(s[:,:,j]-s[:,:,0])/s[:,:,j]
    for b,d in enumerate([*g,g.mean(0)]):
        check([d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),(d>0).sum(),d.min(),d.argmin()],z['effects'][b][j])
print('checked links, prior-only teaching, examples, consumer fits, errors and comparisons')
