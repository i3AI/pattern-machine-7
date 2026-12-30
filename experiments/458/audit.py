from run import *
R=json.loads((here/'results.json').read_text())
assert [z['seed'] for z in R]==list(range(45800,45820))
def code(x,w,p,q):
    ans=[]
    for a,t in q:
        u=x
        for k in paths[a]:u=u@w[k]
        v=u
        for k in paths[t+1]:v=v@w[k]
        ans.append((norm(u@p)*norm(v@p)).sum(1)>.5)
    return np.stack(ans,1)
for z in R:
    seed=z['seed'];e,b,t,a,d,data=samples(seed)
    assert np.array_equal(z['start'],a) and np.array_equal(z['goal'],d)
    for j,(clear,noisy,phase,o) in enumerate(data):
        assert np.array_equal(phase,z['phases'][j])
        assert np.allclose(noisy[0]-clear[0],np.resize(o,noisy[0].shape))
        assert np.allclose(np.array(noisy[2:])-clear[2],o[phase])
    for j,v in enumerate(z['methods']):
        inputs=[h[int(j<4)] for h in data]
        for l,(x,k,h,h2) in enumerate(inputs):
            w=train(x,k);p=np.array(v['p'][l]);m=w.mean(0)
            if j in [1,4]:assert np.array_equal(p,np.eye(48))
            else:
                if j==2:mat=np.cov(x[:-1].T)
                elif j==3:mat=m@m.T
                else:mat=sum((r-m)@(r-m).T for r in w)
                s,u=np.linalg.eigh(mat);u=u[:,-24:]
                assert np.allclose(p@p.T,(u*(1 if j==2 else s[-24:]))@u.T)
            assert np.array_equal(code(np.vstack((h,h2)),w,p,v['q']).reshape(2,24,-1),v['codes'][l])
        c=np.array(v['codes']);assert np.isclose(v['flips'],(c[:,0]!=c[:,1]).mean())
        ix=np.array(v['ix']);end=a.copy()
        for i,path in enumerate(ix):
            for button in paths[path]:end[i]=e[end[i],button]
        assert np.array_equal(end,v['end']) and (end==d).mean()==v['score']==z['score'][j]
        for ex in z['examples']:
            i=ex['i'];r=ex['rows'][j];assert np.array_equal(r['x'],h[a[i]]) and np.array_equal(r['y'],inputs[0][2][d[i]])
            dest=[]
            for path in paths:
                u=h[a[i]]
                for button in path:u=u@w[button]
                dest.append(u)
            choices=code(np.array(dest),w,p,v['q'])
            assert np.array_equal(choices[ix[i]],v['chosen'][i]) and np.allclose(dest[ix[i]],r['forecast'])
            assert (choices!=c[0,0,d[i]]).sum(1).argmin()==ix[i]
            truth=b[1,end[i]].copy()
            if j<4:truth+=data[1][3][(z['phases'][1][0][a[i]]+len(paths[ix[i]]))%3]
            assert np.array_equal(truth,r['truth'])
    h,r,v,m,c,f=z['score']
    checks=[h>=.8,c-h<=.1,h-r>=.2,h-v>=.2,h-m>=.2,z['methods'][0]['flips']<=.05,c-f<=.1]
    assert checks==z['checks'] and all(checks)==z['passes'] and (c>=.8)==z['viable']
    print(seed,np.round(z['score'],3),np.where(np.logical_not(checks))[0])
for k in ('checks','passes','viable','score'):
    y=np.array([z[k] for z in R]);print(k,y.mean(0),y.std(0))
print('flips',np.mean([[v['flips'] for v in z['methods']] for z in R],0))
print('goals',sum(len(z['goal']) for z in R))
