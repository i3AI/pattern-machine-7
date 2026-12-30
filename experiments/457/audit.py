from run import *
R=json.loads((here/'results.json').read_text())
assert [v['seed'] for v in R]==list(range(45700,45720))
def check(data,q):
    assert q[:12]==[list(x) for x in roots]
    for j in [12,18]:
        pool=[[paths.index((a,)+paths[p]),k] for a in range(3) for p,k in q[0 if j==12 else 12:j]]
        for m in range(j,j+6):
            state=np.packbits(read(data,q[:m]),axis=1)
            groups=np.unique(state,axis=0,return_inverse=True)[1].ravel()
            result=[]
            for p,k in pool:
                n=np.bincount(2*groups+data[:,p,k])
                result.append(n@n)
            assert pool.pop(np.argmin(result))==q[m]
def compose(z,w,p):
    for a in p:z=z@w[a]
    return z
def direct(z,w):
    ans=[]
    for p in paths[:13]:
        h=compose(z,w,p)
        ans.append([(norm(h)*norm(compose(h,w,k))).sum(1)>.5 for k in paths[1:13]])
    return np.array(ans).transpose(2,0,1)
for v in R:
    seed=v['seed'];rng,e,b,walks=world(seed)
    wa,wb=[train(*w) for w in walks]
    t=[]
    for p in paths:
        s=np.arange(24)
        for k in p:s=e[s,k]
        t.append(s)
    t=np.array(t).T
    g=t[:,1:40]==np.arange(24)[:,None]
    true=g[t[:,:13],:12]
    a,d=np.array([(i,j) for i,row in enumerate(t) for j in range(24) if j in row and j not in row[:13]]).T
    assert np.array_equal(a,v['start']) and np.array_equal(d,v['goal'])
    u=walks[0][0][:-1];data=bank(u,wa)
    assert np.array_equal(data[:64],direct(u[:64],wa))
    q=v['qs'];check(data,q[0]);check(true[(u@b[0].T).argmax(1)],q[6])
    for j in (1,2):assert np.array_equal(questions(data,names[j],seed),q[j])
    ix=np.array(v['idx']);end=t[a[:,None],ix]
    assert np.array_equal(end,v['end'])
    z=read(true,q[-1])
    assert np.array_equal(ix[:,6],(z[t[a]]!=z[d,None]).sum(2).argmin(1))
    x=b[1,a]+.2*rng.normal(size=(len(a),48));y=b[0,d]+.2*rng.normal(size=x.shape)
    for ex in v['examples']:
        i=ex['i'];assert np.array_equal(x[i],ex['x']) and np.array_equal(y[i],ex['y'])
        dest=np.stack([compose(x[i],wb,p) for p in paths])
        assert np.allclose(dest[ix[i,:6]],ex['forecast']) and np.array_equal(b[1,end[i,:6]],ex['actual'])
        B=direct(dest,wb);A=direct(y[i:i+1],wa)
        for j in range(7):
            if j<4:out,goal=read(B,q[j]),read(A,q[j])[0]
            elif j<6:
                m=24 if j==4 else 39
                out,goal=signature(dest,wb)[:,:m],signature(y[i:i+1],wa)[0,:m]
            else:out,goal=z[t[a[i]]],z[d[i]]
            assert (out!=goal).sum(1).argmin()==ix[i,j]
            assert np.array_equal(out[ix[i,j]],ex['output'][j]) and np.array_equal(goal,ex['target'][j])
    scores=(end==d[:,None]).mean(0);assert np.array_equal(scores,v['score'])
    h,r,f,c,l,w,o=scores
    tests=[h>=.8,h>=o-.1,h>=c+.15,h>=r+.05,h>=f+.05,h>=l,o>=.8]
    assert (all(tests[:3]),all(tests[3:6]),tests[-1])==(v['passes'],v['selection'],v['viable'])
    print(seed,len(a),scores.round(3),np.where(np.logical_not(tests))[0])
for k in ('passes','selection','viable','score','unique'):
    t=np.array([v[k] for v in R]);print(k,t.mean(0),t.std(0))
print(sum(len(v['goal']) for v in R))
