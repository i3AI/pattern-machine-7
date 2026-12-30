from run import *
R=json.loads((here/'results.json').read_text())
assert [r['seed'] for r in R]==list(range(43200,43220))
for r,v in zip(R,json.loads((here.parent/'445/results.json').read_text())):
    losses=[];examples=iter(r['examples'])
    for i,j,k,n,x,y,a,b,z,law in prev.world(r['seed']):
        if i<3 or k not in (0,1,n-1):continue
        old=v['examples'][3*i+min(k,2)]['models'][1]
        m=np.array(old['stored']);g=np.array(old['weights'])
        for size in (2,16):
            e=next(examples)
            X=x[:size];Y=y[:size]
            assert e['size']==size and e['visit']==i and e['block']==k
            assert np.array_equal(X,e['observations']) and np.array_equal(Y,e['seen'])
            err=((X@m-Y)**2).sum((1,2))
            likelihood=np.exp(-(err-err.min())/.6)
            post=likelihood*(.9*g+.1/len(g));post/=post.sum()
            assert np.allclose(post,e['post']) and np.allclose(g,e['prior'])
            def update(c,p=24):
                return c+X.T@np.linalg.solve(X@X.T+p*np.eye(size),Y-X@c)
            u=np.average(m,axis=0,weights=post)
            prior=np.array(old['matrix'])
            zero=np.zeros_like(u)
            est=np.stack([update(zero,2),prior,update(prior),update(b),update(u),u,update(np.average(m,axis=0,weights=likelihood)),zero])
            pred=x[32::2]@est
            assert np.allclose(e['pred'],pred[:,0]) and np.array_equal(e['target'],y[32])
            assert np.allclose(e['components'],x[32]@m)
            altered=y.copy();altered[size:]+=100
            assert np.allclose(infer(m,g,b,x[:size],altered[:size])[0],est)
            losses.append(((pred-y[32::2])**2).mean((1,2)))
    loss=np.stack(losses).reshape(9,3,2,8)
    assert np.allclose(loss,r['loss'])
    s=loss.mean(0);assert np.allclose(s,r['scores'])
    a=s[2,0];b=s[0,1];avg=s.mean((0,1))
    tests=[a[4]/a[0]<=.7,(a[4]-.01)/a[1]<=1.1,b[4]/b[1]<=.7,b[4]/b[2]<=.8,(b[4]-.01)/b[0]<=1.1,a[4]/a[3]<=.8,b[4]/b[3]<=.8]
    assert r['tests']==tests and r['passes']==all(tests) and r['opportunity']==(a[1]/a[0]<=.7 and b[1]/b[0]>=1.25)
    assert r['fit']==(avg[4]/avg[5]<=.95) and r['weight']==(avg[4]/avg[6]<=.95)
    print(r['seed'],np.where(np.logical_not(tests))[0],r['fit'],r['weight'])
for k in ('tests','passes','opportunity','fit','weight'):print(k,np.sum([r[k] for r in R],0))
s=np.array([r['scores'] for r in R])
print(s.mean(0).round(5),s.std(0)[:,:,4].round(5),s.mean((0,1,2)).round(5))
