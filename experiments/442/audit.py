from run import *
R=json.loads((here/'results.json').read_text())
assert [a['seed'] for a in R]==list(range(43200,43220))
changed=[];repeat=[];held=[];new=[]
for a,b in zip(R,json.loads((here.parent/'441/results.json').read_text())):
    last,first,visits=stream(a['seed'],np.array(b['sensor']))
    log=np.array(a['log'])
    assert np.allclose(log[:,27:].sum(1),1)
    early=[];late=[]
    for i,(j,v) in enumerate(visits):
        z=log[log[:,0]==i]
        assert np.all(z[:,1]==j) and np.array_equal(z[:,2],np.arange(len(v)))
        assert np.array_equal(z[:,14],z[:,3+(j if j<3 else 9)])
        if j<3:
            early.append(z[1:3,3:15].mean(0))
            if j==a['withheld']:held.append(early[-1])
            if i:
                (changed if j!=visits[i-1][0] else repeat).append(z[0])
        else:
            late.append(z[-4:,3:15].mean(0));new.append(z[1:3,3:15].mean(0))
        for e in a['examples'][i*3:i*3+3]:
            k=e['k'];p=np.array(e['pred'])
            x=v[k-1][-1] if k else (visits[i-1][1][-1][-1] if i else first[-1])
            assert np.allclose(x,e['x']) and np.allclose(v[k][0],e['target'])
            assert np.allclose(p[:8],x@e['s']@np.array([*a['aligned'],e['local'],np.zeros((8,8)),*a['library']]))
            for h,(w,c) in enumerate(zip(e['weights'],[p[:5],p[3:5],p[[5,6,7,3,4]]])):
                assert np.allclose(p[h+8],(w*c).sum(0)) and np.allclose(np.sum(w,0),1)
    f=np.mean(early,0);g=np.mean(late,0)
    assert np.allclose(f,a['early']) and np.allclose(g,a['late'])
    tests=[f[8]/f[9]<=.8,f[8]/f[10]<=.8,(f[8]-.02)/1.5<=f[11],(g[8]-.01)/g[9]<=1.1]
    assert a['checks']==tests and all(tests)==a['passes'] and (f[11]<.4)==a['viable']
    m=Reuse(np.array(a['library']),np.array(b['best'][0][2]),last,first)
    y=visits[0][1][0].copy()
    from copy import deepcopy
    for t in (0,7,8,37,63):
        alt=y.copy();alt[t:]+=2
        assert np.array_equal(deepcopy(m).block(alt)[0][:,:t+1],deepcopy(m).block(y)[0][:,:t+1])
    print(a['seed'],np.where(np.logical_not(tests))[0],f[8:].round(4),g[8:10].round(4))
for key in ('checks','passes','viable'):print(key,np.sum([a[key] for a in R],0))
for key in ('early','late'):
    z=np.array([a[key] for a in R])
    print(key,z.mean(0).round(5),z.std(0)[8:].round(5))
for z in (changed,repeat):
    m=np.mean(z,0)
    print('switches',len(z),m[3:15].round(4),m[15:27].round(4))
print('withheld',np.mean(held,0)[8:],'novel early',np.mean(new,0)[8:])
