from run import *
rows=json.loads((here/'results.json').read_text())
s=json.loads((here/'estimates.json').read_text())
def check(x,y):np.testing.assert_allclose(x,y,atol=1e-9,rtol=1e-9)
for key,v in estimate(rows).items():check(s[key],v)
def fit(y,j,p):
    z=y[:p,1-j].reshape(-1,4,4).mean(2)
    x=np.column_stack([z[:-1],z[1:]])
    w=.9**np.arange(p-2,-1,-1)[:,None]
    return np.linalg.solve(x.T@(w*x)+(.1+.9**(p-1))*np.eye(8),x.T@(w*y[2:p+1,j]))
for r in rows:
    y,c,starts=prev.world(r['seed'],r['d'])
    for e in r['traces']:
        j,t,l=e['j'],e['t'],e['l']
        assert t==starts[l]+6
        ids=np.arange(31,starts[l],32)[::-1][:40]
        check(e['age'],t-ids)
        match=c[ids]==c[t]
        check(match,e['same'])
        altered=y.copy();altered[t+1:,j]=np.nan
        z=altered[t-6:t+8,1-j].reshape(-1,4,4).mean(2)
        X=np.column_stack([z[:-1],z[1:]])
        alt=altered[:starts[l]].copy()
        alt[c[:starts[l]]==c[t],1]*=-1
        check(alt**2,y[:starts[l]]**2)
        preds=[];means=[]
        for key,v in [('w',altered),('u',alt)]:
            bank=np.stack([fit(v,j,p) for p in ids])
            est=X@bank
            errors=((est[:,:5]-altered[t-4:t+1,j])**2).sum((1,2))
            w=np.exp(-6*errors/((altered[t-4:t+1,j]**2).sum()+.8));w/=w.sum()
            check(w,e[key])
            if key=='w':
                equal=est.mean(0);check(w[match].sum()-match.mean(),e['mass'])
            preds.append(np.einsum('i,ijk->jk',w,est))
            means.append(est[match].mean(0))
        P=np.stack(preds+means+[X@fit(altered,j,t),equal,equal*0])[:,5:]
        check(P[:,0],e['out']);check(e['target'],y[t+1,j]);check(e['message'],X[5])
        check(((P-y[t+1:t+9,j])**2).mean((1,2)),e['loss'])
    for j in (0,1):
        check(np.mean([e['loss'] for e in r['traces'][j::2]],0),r['cost'][j])
        check(np.mean([e['mass'] for e in r['traces'][j::2]]),r['mass'][j])
print('288 intervention pairs, independent history fits, masked future and all measurements passed')

