from run import *
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
def fit(u,v):return np.linalg.lstsq(np.vstack([u,.5*np.eye(8)]),np.vstack([v,np.zeros((8,8))]),rcond=None)[0]
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    x,y,z,other,q,T,ws,rule,view=world(k)
    assert all(w.sum()==96 for w in [ws[0],ws[2],ws[3]])
    assert (rule[ws[1]]!=view[ws[1]]).all() and (rule[ws[3]]==view[ws[3]]).all()
    n=len(x);P=np.zeros((n,8,8,8));P[:,7]=T
    slots=[];total=np.zeros((8,8));ii,jj=np.triu_indices(8,1)
    for t,actual,h,log in steps(x,y):
        u=x[t-32:t];v=y[t-32:t]
        a=fit(u,v);b=fit(u[-8:],v[-8:]);g=a@a.T
        bank=np.array([s[0]/s[3] for s in slots]) if slots else np.zeros((1,8,8))
        raw=np.array([s[1]/s[3] for s in slots]) if slots else bank
        cov=np.array([s[2]/s[3] for s in slots]) if slots else bank
        er=np.mean((((u[ii-8]@bank)*u[jj-8]).sum(-1)-(v[ii-8]*v[jj-8]).sum(-1))**2,1)
        j=er.argmin();l=((cov-v[-8:].T@v[-8:]/8)**2).sum((1,2)).argmin()
        check(h,bank);check(er,log['err']);assert j==log['selected'] and l==log['view']
        sl=slice(t,t+8)
        P[sl,:6]=np.stack([bank[j],g,b@b.T,total/max(1,(t-1)//32),bank[l],raw[j]@raw[j].T])
        check(P[t,:6],actual)
        P[sl,6]=bank[np.linalg.norm(bank[None]-T[sl,None],axis=(2,3)).argmin(1)]
        for e in r['samples']:
            if e['start']!=t:continue
            i=e['t'];check(e['history'],u);check(e['responses'],v)
            check(e['recent'],x[i]@a);check(e['short'],x[i]@b);check(e['raw'],x[i]@raw[j]);check(e['actual'],y[i])
            for name,val in log.items():check(e['info'][name],val)
        if t%32==0:
            total+=g
            dist=((bank-g)**2).sum((1,2))
            z0=dist.argmin()
            if len(slots)<6 and dist.min()>.16*(g*g).sum():
                z0=len(slots);slots.append([np.zeros_like(a) for _ in range(3)]+[0])
            for m,item in enumerate([g,a,v.T@v/32,1]):slots[z0][m]+=item
    d=q[:,:,1:]-q[:,:,:1]
    dist=np.einsum('ntai,nmij,ntaj->nmta',d,P,d,optimize=True)
    chooseA=dist[:,:,:,0]<=dist[:,:,:,1]
    f=(np.einsum('nmij,nj->nmi',P,z)*x[:,None]).sum(2);target=(other*y).sum(1)
    for e in r['samples']:
        i=e['t'];check(e['x'],x[i]);check(e['z'],z[i]);check(e['target'],target[i]);check(e['out'],f[i])
        j=np.where(np.all(q[i]==e['commands'],axis=(1,2)))[0].item();check(e['dist'],dist[i,:,j])
    for m,w in enumerate(ws):
        check((chooseA[w]==chooseA[w,7:8]).mean((0,2)),r['acc'][m])
        check(((f[w]-target[w,None])**2).mean(0),r['cost'][m])
s=json.loads((here/'estimates.json').read_text())
idx=np.random.default_rng([517,2]).integers(0,24,(50000,24))
for key in ['acc','cost']:check(np.mean([r[key] for r in rows],0),s[key])
for i,j in np.ndindex(6,8):
    d=np.array([100*(r['acc'][i][0]-r['acc'][i][j]) for r in rows])
    check(s['effects'][i][j],[d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),sum(d>0),min(d),d.argmin()])
print('verified all bank assignments, independent direct fits, examples, decisions, costs and intervals')
