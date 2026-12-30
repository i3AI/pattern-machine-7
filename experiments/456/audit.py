from run import *
R=json.loads((here/'results.json').read_text())
assert [v['seed'] for v in R]==list(range(45600,45620))
def apply(start,e):
    loc=[]
    for p in paths:
        u=start.copy()
        for k in p:u=e[u,k]
        loc.append(u)
    return np.array(loc).T
for v in R:
    r,e,b,walks=world(v['seed']);assert np.array_equal(e,v['edges'])
    for (x,a),w in zip(walks,v['weights']):
        for k in range(3):
            h=x[:-1][a==k]
            assert np.allclose((h.T@h+.001*len(h)*np.eye(48))@w[k],h.T@x[1:][a==k])
    t=apply(np.arange(24),e)
    G=(t[:,1:40]==np.arange(24)[:,None]).astype(int)
    valid=[]
    for j in range(24):
        for k in range(24):
            if k in t[j] and k not in t[j,:13]:valid.append((j,k))
    a,g=np.array(valid).T
    assert np.array_equal(v['start'],a) and np.array_equal(v['goal'],g)
    ix=np.array(v['idx']);u=t[a[:,None],ix]
    assert np.array_equal(u,v['end'])
    score=(u==g[:,None]).mean(0);assert np.array_equal(score,v['score'])
    assert np.array_equal(ix[:,7],(G[t[a]]!=G[g,None]).sum(2).argmin(1))
    assert np.isclose(v['chance'],(t[a]==g[:,None]).mean())
    x=b[1,a]+.2*r.normal(size=(len(a),48));y=b[0,g]+.2*r.normal(size=x.shape);d=b[1,g]+.2*r.normal(size=x.shape)
    ca,cb=[Count(*z) for z in walks]
    assert np.array_equal(ix[:,6],match(cb.sig[apply(cb.code(x),cb.edges)],ca.sig[ca.code(y)]))
    dest=roll(x,np.array(v['weights'][1]),4)
    for j,z in [(4,y),(5,d)]:assert np.array_equal(ix[:,j],(norm(dest)@norm(z)[:,:,None])[:,:,0].argmax(1))
    for ex in v['examples']:
        i=ex['i'];assert np.array_equal(x[i],ex['x']) and np.array_equal(y[i],ex['goal'])
        assert np.allclose(dest[i,ix[i]],ex['predictions']) and np.array_equal(b[1,u[i]],ex['truth'])
        for j,z in enumerate(ex['steps']):assert np.allclose(np.array(z['x'])@v['weights'][j][z['button']],z['forecast'])
        def sig(w,m):
            outputs=[]
            for p in tests:
                f=w
                for k in p:f=f@m[k]
                outputs.append((norm(w)*norm(f)).sum(1)>.5)
            return np.stack(outputs,1).astype(int)
        sa=sig(y[i:i+1],v['weights'][0]);sb=sig(dest[i],v['weights'][1])[None]
        assert np.array_equal(sa[0],ex['a']) and np.array_equal(sb[0,ix[i,0]],ex['b'])
        for j,(q,p) in enumerate([(sb,sa),(sb[:,:,:3],sa[:,:3]),(rates(sb),rates(sa)),(sb,sa[:,[tests.index(tuple(2-k for k in t)) for t in tests]])]):
            assert match(q,p)[0]==ix[i,j]
    checks=[score[0]>=.75,score[7]-score[0]<=.10,*[score[0]-score[j]>=.25 for j in (4,1,2,3)]]
    assert checks==v['checks'] and v['passes']==all(checks) and v['viable']==(min(score[5],score[7])>=.8) and v['tie']==(abs(score[0]-score[6])<=.05)
    print(v['seed'],v['unique'],len(g),np.flatnonzero(np.logical_not(checks)),score[[0,6,7]].round(3))
for key in ('checks','passes','viable','tie'):print(key,np.sum([v[key] for v in R],0))
for k in ('score','chance','err','unique','counts'):
    z=np.array([v[k] for v in R]);print(k,z.mean(0),z.std(0))
print('goals',sum(len(v['goal']) for v in R),'length',np.mean([np.mean([len(paths[p[0]]) for p in v['idx']]) for v in R]))
