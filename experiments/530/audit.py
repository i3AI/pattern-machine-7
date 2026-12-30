from run import *
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9)
def tiles(x):return x.reshape(7,4,7,4).transpose(0,2,1,3).reshape(49,16)
rows=json.loads((here/'results.json').read_text())
old=json.loads((here.parent/'529/results.json').read_text())
for k,row in enumerate(rows):
    y,_=world(k);ex={e['t']:e for e in row['samples']}
    if not k:
        z=y.copy();z[105:]=1-z[105:]
        for (t,*a),(_, *b) in zip(receive(y,k),receive(z,k)):
            if t>104:break
            for i,j in zip(a,b):check(i,j)
    hist=[[] for _ in range(4)];targets=[];j=0
    for t,u,p,w in receive(y,k):
        f=tiles(p[5]);b=f.mean(1);v=u.flatten()
        T=tiles(y[t+7]);expected=[]
        for i,a in enumerate((v,v,u[:,[4,5,6,0,1,2,3]].flatten(),np.zeros(49))):
            X=np.column_stack([np.ones(49),b,a,f.std(1),abs(a-b)])[:,:1 if i==1 else 5]
            if t in ex or t in (4,8,12,16):
                A=np.vstack([np.eye(X.shape[1]),*hist[i][:-1]])
                h=np.concatenate([np.zeros(X.shape[1]),*targets[:-1]])
                check(np.clip(X@np.linalg.lstsq(A,h,rcond=None)[0],0,1),w[i].flatten())
            hist[i].append(X*(a-b)[:,None])
            expected.append(f+w[i].reshape(49,1)*(a-b)[:,None])
        targets.append(T.mean(1)-b)
        expected.extend([f+.5*(v-b)[:,None],f])
        for a,z in zip(expected,p):check(a.clip(0,1),tiles(z))
        if t%24 not in [4,8,12,16]:continue
        assert t==24*(j//4)+4*(j%4+1)
        check([np.mean((a-T.mean(1))**2) for a in (v,b)],np.array(old[k]['values'][j])[2,[0,4]])
        check(((p-y[t+7])**2).mean((1,2)),row['values'][j])
        if t in ex:
            for key,a in dict(out=p,w=w,u=u,x=y[t],prev=y[t-1],target=y[t+7],cost=row['values'][j]).items():check(ex[t][key],a)
        j+=1
    assert j==240
    a=np.array(row['values']).reshape(60,4,6)
    check([v.mean((0,1)) for v in (a,a[:24],a[24:40],a[40:48],a[48:],a[24:])],row['cost'])
c=np.array([r['cost'] for r in rows]);s=json.loads((here/'estimates.json').read_text());check(c.mean(0),s['cost'])
idx=np.random.default_rng([530,2]).integers(0,12,(50000,12))
for p,i,j in np.ndindex(6,3,6):
    a=c[:,p,j];d=100*(a-c[:,p,[0,1,4][i]])/a
    check(s['effects'][p][i][j],[d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),sum(d>0),min(d),d.argmin()])
print('verified delayed fits, prefix, inherited coarse predictions, controls, examples, scores and intervals')

