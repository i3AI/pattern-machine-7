from run import *
R=json.loads((here/'results.json').read_text())
assert [v['seed'] for v in R]==list(range(46000,46020))
def verify(x,indices,mode):
    x=x.reshape(len(x),156).astype(float)
    g=np.zeros(len(x),int);used=[]
    if mode==0:x-=x.mean(0)
    for j in indices:
        assert j not in used
        if mode==0:
            gain=(x*x).sum(0)
            gain[used]=-np.inf
            assert gain.max()-gain[j]<1e-7
            if gain[j]>=1e-8:x-=np.outer(x[:,j],x[:,j]@x)/gain[j]
        else:
            n=np.bincount(g);yes=np.stack([x[g==k].sum(0) for k in range(len(n))])
            gain=(yes*(n[:,None]-yes)).sum(0);gain[used]=-np.inf
            assert gain.argmax()==j
            g=np.unique(2*g+x[:,j],return_inverse=True)[1].ravel()
        used.append(j)
for v in R:
    s=setup(v['seed']);a=s['a'];d=s['d']
    assert np.array_equal(a,v['start']) and np.array_equal(d,v['goal'])
    for j,m in enumerate(v['methods']):
        q=m['q']
        if j<2:verify(s['A'][:-1],[12*p+i for p,i in q],j)
        else:assert np.array_equal(q,select(s['A'][:-1],names[j],v['seed']))
        code=lambda z:read(z,q).astype(float)
        g=code(s['goal']);c=code(s['cand'])
        ix=(c[a]!=g[d,None]).sum(2).argmin(1)
        assert np.array_equal(ix,m['ix'])
        end=a.copy()
        for i,k in enumerate(ix):
            for button in paths[k]:end[i]=s['e'][end[i],button]
        assert np.array_equal(m['end'],end)
        for ex in m['routes']:
            i=ex['i'];assert np.array_equal(ex['target'],g[d[i]]) and np.array_equal(ex['output'],c[a[i],ix[i]])
            assert np.array_equal(ex['x'],s['x'][a[i]]) and np.array_equal(ex['y'],s['y'][d[i]])
            assert np.allclose(ex['forecast'],s['dest'][a[i],ix[i]])
        gallery=code(s['gallery']);assert np.array_equal(m['gallery'],gallery)
        assert m['rank']==np.linalg.matrix_rank(bias(gallery))
        w=fit(code(s['A']),s['ak']);z=code(s['initial']);scores=[(end==d).mean()];local=[]
        for n,k in enumerate(s['acts'].T,1):
            z=np.einsum('ni,nij->nj',bias(z),w[k])
            if n not in (1,4):continue
            item=m['out'][n//4];rooms,pic,target,raw,low=s['test'][n//4]
            assert np.array_equal(rooms,item['rooms'])
            dist=((z[:,None]-gallery)**2).sum(-1)
            assert np.allclose(dist.min(1),dist[np.arange(len(z)),item['pred']])
            assert np.array_equal(closest(code(low),gallery),item['local'])
            assert np.allclose(((z-code(target))**2).mean(1),item['err'])
            for ex in item['examples']:
                i=ex['i']
                for key,val in [('output',z),('code',code(s['initial'])),('x',s['start']),('lower',code(low)),('raw',raw),('target',code(target)),('actual',pic)]:
                    assert np.allclose(ex[key],val[i])
            scores.append((rooms==item['pred']).mean());local.append((rooms==item['local']).mean())
        assert scores+local==m['scores']
    h,l,r,o=[m['scores'] for m in v['methods']]
    checks=[h[0]>=.8,o[0]-h[0]<=.1,min(h[1:3])>=.75,h[3]-h[1]<=.1,h[4]-h[2]<=.1,h[2]-o[2]>=.15]
    assert v['checks']==checks and all(checks)==v['passes'] and v['choice']==(h[2]-max(l[2],r[2])>=.10)
    print(v['seed'],[m['rank'] for m in v['methods']],np.round([h[0],h[2],l[2],r[2],o[2]],3),np.where(np.logical_not(checks))[0],v['choice'])
for key in ('checks','passes','choice'):print(key,np.sum([v[key] for v in R],0))
for key in ('rank','scores','err'):
    x=np.array([[m[key] if key!='err' else [np.mean(z['err']) for z in m['out']] for m in v['methods']] for v in R])
    print(key,x.mean(0),x.std(0))
print(sum(len(v['goal']) for v in R))
