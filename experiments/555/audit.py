from run import *
rows=json.loads((here/'results.json').read_text())
s=json.loads((here/'estimates.json').read_text())
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-9)
for key,v in estimate(rows).items():check(v,s[key])
for r in rows:
    y,c,starts=prev.world(r['seed'],r['d'])
    for idx,g in enumerate(r['values']):
        if idx<8:assert len(g)==(48 if idx<4 else 40)
        check(np.mean(np.array(g)[:,3:],0),r['cost'][idx])
    for j in (0,1):
        masses=[]
        for flip in (0,1):
            m=schedule(r['seed'],y,starts,flip)
            alt=y.copy();alt[~m]=np.nan
            scores={a[1]:(p,a[3:]) for p,g in enumerate(r['values'][j::2]) for a in g if a[0]==flip}
            source=alt[:,1-j].reshape(-1,4,4).mean(2)
            X=np.column_stack([source[:-1],source[1:]])
            good=np.where(m[:-2,1-j]&m[1:-1,1-j]&m[2:,j])[0]+1
            def fit(t):
                a=good[good<t]
                x=X[a-1];v=.9**np.arange(len(a)-1,-1,-1)[:,None]
                return np.linalg.solve(x.T@(x*v)+(.1+.9**len(a))*np.eye(8),x.T@(alt[a+1,j]*v))
            bank={i:fit(i) for i in range(31,len(y),32)}
            for t,P,w,retro,valid,ids,x in path(alt,m,j):
                if t not in scores:continue
                p,v=scores.pop(t)
                check(((P-y[t+1,j])**2).mean(1),v)
                l=np.searchsorted(starts,t+1,'right')-1
                if m[t+1,j]:
                    assert p==4
                    continue
                assert p==2*int(c[t] not in c[:starts[l]])+int(t+1-starts[l]>=56)
                times=np.arange(31,t+1,32)[::-1][:40]
                check(times,ids)
                a=good[good<t][-5:]
                check(valid,np.r_[True,times<=a[0]])
                Q=alt[a+1,j];maps=np.stack([fit(t)]+[bank[i] for i in times])
                Z=X[a-1]@maps
                for b in (0,1):
                    if b:Z[0]=np.stack([X[i-1]@fit(i) for i in a])
                    loss=np.mean((Z-Q)**2,(1,2))
                    u=np.exp(-6*loss/(.01+(Q**2).mean()))
                    if b:u[~valid]=0
                    u/=u.sum()
                    check(u,w if b else retro)
                if p==0:
                    same=np.r_[False,(times<starts[l])&(c[times]==c[t])]
                    masses.append(w[same].sum()-same[valid].mean())
                for e in r['samples']:
                    if e['j']==j and e['flip']==flip and e['t']==t:
                        check(e['out'],P);check(e['message'],x);check(e['target'],y[t+1,j]);check(e['w'],w);check(e['retro'],retro)
            assert not scores
        check(np.mean(masses),r['mass'][j])
print('All masked streams, 4224 gaps at the tick level with prospective and retrospective weights, examples and splits verified')

