from run import *
from pm7.integrated.r443.combine import design
R=json.loads((here/'results.json').read_text())
assert [r['seed'] for r in R]==list(range(43200,43220))
diags=[]
for row in R:
    seed=row['seed'];rev=seed%2
    r=np.random.default_rng([seed,443])
    a=world(r,192,rev,np.eye(8));b=world(r,128,rev,prev.orth(r))
    train=a[2][:128]
    weights=list(map(np.array,row['weights']))
    for h,w in zip(design(train,a[3][:128]),weights):
        t=train[2:].reshape(len(h),-1)
        assert np.allclose((h.T@h+.001*len(h)*np.eye(h.shape[1]))@w,h.T@t)
    for j,(x,y,s,c,truth) in enumerate(([v[126:] for v in a],b)):
        assert np.allclose(truth@truth.transpose(0,2,1),.81*np.eye(8))
        left,right=truth[:-2],truth[1:-1]
        assert np.allclose((right@left if rev else left@right)/.9,truth[2:])
        estimates=[]
        for u,w in ((s,weights[0]),(c,weights[5])):
            A,B=w.reshape(2,8,8)
            estimates.append(u[:-2]@A@u[1:-1]+u[1:-1]@B@u[:-2])
        z=np.array(row['logs'][j])
        for idx,est in zip((0,5),estimates):
            assert np.allclose(z[:,idx,0],np.mean((x[2:]@est-y[2:])**2,(1,2)))
            assert np.allclose(z[:,idx,1],np.mean((truth[2:]-est)**2,(1,2)))
        for e in row['examples'][3*j:3*j+3]:
            i=e['i'];v=np.array(e['maps'])
            assert np.allclose(e['s'],s[i:i+2]) and np.allclose(e['x'],x[i+2,0]) and np.allclose(e['target'],y[i+2,0])
            assert np.allclose(x[i+2,0]@v,e['out']) and np.allclose(np.mean((x[i+2]@v-y[i+2])**2,(1,2)),z[i,:,0])
            assert np.allclose(v[6],train[2:][(((train[:-2]-s[i])**2+(train[1:-1]-s[i+1])**2).sum((1,2))).argmin()])
    m=z[:,:,0].mean(0)
    checks=[(m[0]-.02)/1.25<=m[7],*[m[0]/m[k]<=.75 for k in (1,2,6,3,8)]]
    assert checks==row['checks'] and row['passes']==all(checks) and row['viable']==(m[7]<.5) and row['gain']==(m[0]<=.9*m[5])
    d=weights[0].reshape(2,8,8)[[rev,1-rev]]
    diags.append([np.trace(w)/8 for w in d])
    print(seed,np.where(np.logical_not(checks))[0],row['gain'],m[[0,4,5,7]].round(4))
for key in ('passes','checks','gain','viable'):print(key,np.sum([r[key] for r in R],0))
for j in (0,1):
    z=np.array([r['logs'][j] for r in R])
    print(j,z.mean((0,1)).T.round(5),z.mean(1).std(0)[:,0].round(5),z[:,0,:,0].mean(0).round(5))
print('diagonals',np.mean(diags,0),np.min(diags,0),np.max(diags,0))
