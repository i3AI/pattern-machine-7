from run import *
rows=json.loads((here/'results.json').read_text())
s=json.loads((here/'estimates.json').read_text())
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-9)
for name,a in estimate(rows).items():check(a,s[name])
for r in rows:
    y,c,start=world(r['seed'],r['d'])
    check(start,r['starts'])
    for j in (0,1):
        source=y[:,1-j].reshape(-1,4,4).mean(2)
        X=np.column_stack([source[:-1],source[1:]])
        Y=y[2:,j]
        cache={}
        def fit(t,context=False):
            if (t,context) in cache:return cache[t,context]
            ids=np.arange(t-1)
            if context:ids=ids[(c[ids]==c[t])&(c[ids+2]==c[t])]
            w=.9**np.arange(len(ids)-1,-1,-1)[:,None]
            A=X[ids];B=Y[ids]
            coef=np.linalg.solve(A.T@(A*w)+(.1+.9**len(A))*np.eye(8),A.T@(B*w))
            cache[t,context]=coef
            return coef
        for e in r['traces']:
            t=e['t'];assert t==start[e['l']]+[6,55][e['b']]
            times=[t]+list(range(31,t+1,32))[-40:][::-1]
            check(t-np.array(times[1:]),e['age'])
            bank=np.stack([fit(i) for i in times])
            target=y[t-4:t+1,j]
            loss=((X[t-6:t-1]@bank-target)**2).mean((1,2))
            w=np.exp(-6*loss/((target**2).mean()+.01));w/=w.sum()
            check(w,np.array(e['w'])[:,j])
            same=c[times[1:]]==c[t]
            check(w[1:][same].sum(),e['mass'][j]);check(same.sum()/len(bank),e['uniform'])
            masked=y[t-1:t+8].copy();masked[2:,j]=np.nan
            inputs=np.stack([pairs(masked,i)[j] for i in range(1,9)])
            Z=inputs@bank
            p=np.stack([np.einsum('i,ijk->jk',w,Z),Z[0],Z.mean(0),np.einsum('i,ijk->jk',w[::-1],Z),inputs@fit(t,True),Z[0]*0])
            check(np.mean((p-y[t+1:t+9,j])**2,(1,2)),e['loss'][j])
            for a in r['samples']:
                if a['j']==j and a['t']==t:
                    check(a['out'],p[:,0]);check(a['target'],y[t+1,j]);check(a['message'],inputs[0]);check(a['w'],w)
        for i in range(j,8,2):
            g=[e for e in r['traces'] if 4*e['new']+2*e['b']+j==i]
            check(np.mean([e['loss'][j] for e in g],0),r['cost'][i])
            check(np.mean([e['mass'][j]-e['uniform'] for e in g]),r['mass'][i])
print('All 1056 masked gaps replayed with independent history-only fits, weights, samples and summaries')

