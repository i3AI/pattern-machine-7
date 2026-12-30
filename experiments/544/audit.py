from run import *
def check(x,y):np.testing.assert_allclose(x,y,atol=1e-9)
def replay(x,e,U,r,ids,a):
    obs=[]
    for j,u in enumerate(ids):
        x=.8*x+a[j]*U[u]
        v=x+r[j,1]-r[j,0]
        obs.append((v-.8*e)*a[j]);e=v
    return x,e,np.array(obs)
rows=json.loads((here/'results.json').read_text())
for r in rows:
    k=r['seed'];train,truth,rand,test,probes,signs,offsets,qs=practice(k,r['d'])
    M,E,bg,ids,sgn,conditions=train
    check(truth,r['truth']);check(rand,r['shuffle']);check(probes,r['probes'])
    check(conditions[:16],1);check(conditions[16:].sum(1),4);check(test[:6].sum(1),0)
    check(conditions[:,truth],conditions);check(test[:,truth],test)
    check(truth,np.array(rows[k]['truth']))
    x=np.zeros(784);e=x.copy();tape=[]
    for j,mask in enumerate(conditions):
        check(np.bincount(ids[j]),2)
        x,e,z=replay(x,e,E*mask[:,None],bg[(16*j+np.arange(16))%384],ids[j],sgn[j])
        tape.append(z)
    tape=np.array(tape);T=np.stack([(M[u]+tape[:16][ids[:16]==u].sum(0))/33 for u in range(8)])
    check(T,np.array(r['T']).reshape(8,784))
    trace=np.stack([np.mean(tape[16:][ids[16:]==u].reshape(48,2,784)@T[u],1)/(T[u]@T[u]) for u in range(8)],1)
    check(trace,r['trace']);corr=np.corrcoef(trace.T);np.fill_diagonal(corr,-2)
    peer=corr.argmax(1);check(corr,r['corr']);check(peer,r['partner']);check(np.mean(peer==truth),r['accuracy'])
    for j,mask in enumerate(test):
        for i,P in enumerate(probes):
            F=bg[(offsets[i]+np.arange(8))%384]
            xx,ee,z=replay(x,e,E*mask[:,None],F,np.repeat(P,2),signs[i])
            V=np.array([z[2*l:2*l+2].mean(0)@T[u]/(T[u]@T[u]) for l,u in enumerate(P)])
            a=r['cases'][j][i];check(V,a['values']);q=qs[i]
            left=sorted(set(range(8))-set(P))
            assert bool(set(truth[P])&set(left))==r['split'][i]
            ops=[(u,s) for s in (1,-1) for u in left]
            true=np.array([(.8*xx+s*mask[u]*E[u])@q for u,s in ops])
            check(a['actual'],true)
            for l,p in enumerate([peer,None,None,rand,truth]):
                def flip(u):
                    if l==1:return 1
                    if l==2:return -1 if np.mean(V)<0 else 1
                    return -1 if p[u] in P and V[list(P).index(p[u])]<0 else 1
                v=np.array([(.8*ee+s*flip(u)*T[u])@q for u,s in ops]);check(a['pred'][l],v)
                c=a['chosen'][l];assert abs(v[c]-.04)<=min(abs(v-.04))+1e-10
                check(a['loss'][l],(true[c]-.04)**2-min((true-.04)**2))
            for ex in r['examples']:
                if (i,j)==(ex['i'],ex['j']):
                    for key,value in dict(q=q,estimate=ee,state=xx,mask=mask,reference=F[-1,0],display=F[-1,1]+xx).items():check(np.ravel(ex[key]),value)
    v=np.array([[c['loss'] for c in group] for group in r['cases']]);sel=np.array(r['split'])
    for i,a in enumerate([v[:6],v[6],v[:6,sel],v[:6,~sel]]):
        if a.size:check(a.reshape(-1,5).mean(0),r['cost'][i])
        else:assert r['cost'][i] is None and k==4 and i==3
s=json.loads((here/'estimates.json').read_text())
def verify(v,x):
    idx=np.random.default_rng([544,2]).integers(len(v),size=(50000,len(v)))
    check(x,[v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5]),sum(v>0),min(v),v.argmin()])
for i in range(8):
    part=rows[12*(i//4):12*(i//4+1)]
    verify(np.array([r['accuracy']-1/7 for r in part]),s['accuracy'][i//4])
    x=np.array([r['cost'][i%4] for r in part if r['cost'][i%4] is not None]);check(s['cost'][i],x.mean(0))
    assert len(x)==s['count'][i]
    for j,a in enumerate(x.T):verify(a-x[:,0],s['effects'][i][j])
print('verified role learning, disjoint changes, persistent state, probes, all choices and estimates')
