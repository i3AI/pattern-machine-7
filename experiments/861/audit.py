from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    d=dict(np.load(here/f'raw{k}.npz'))
    x,m,p,perm=sample(k)
    assert (p!=np.arange(12)).all() and (m.sum(3)==6).all()
    with np.load(here.parent/f'859/raw{k}.npz') as old,np.load(here.parent/f'860/raw{k}_12.npz') as donor:
        for name,key in [('init','fast'),('slow','upper')]:
            w=donor[key]
            assert np.array_equal(d[name][0],w[2].mean(0)) and np.array_equal(d[name][1],w[3].mean(0))
            assert np.array_equal(d[name][3],w[2,k]) and np.array_equal(d[name][4],old[key][1])
            assert np.allclose(d[name][5],np.mean([np.concatenate([a[q,:12][:,q],a[q,12:24][:,q],a[q,24:25],a[q,25:37][:,q],a[q,37:][:,q]],1) for a,q in zip(w[2],perm)],0))
        if k==0:
            z,h,*_=prev.stream(k)
            w,u=[np.stack([old[key][1]]*12) for key in ['fast','upper']]
            a,b,_=replay(z,h,w,u,1,old)
            assert np.allclose(a,donor['fast'][3]) and np.allclose(b,donor['upper'][3])
            f,g,_=replay(z[:1],h[:1],w,u,1,old)
            l,t,_=replay(z[:1],h[:1],w,u,.5,old)
            assert np.allclose(l,(w+f)/2) and np.allclose(t,(u+g)/2)
            alt,_=trial(np.where(m,x,71),m,d['init'],d['slow'],p)
            for key in d:
                if key not in ('init','slow','scores'):assert np.array_equal(alt[key],d[key])
    costs=[]
    for j in range(5):
        z=x[64:] if j==2 else x[:64]
        if j in [1,2,4]:z=np.stack([z[:,a,:,p[a]].transpose(1,2,0) for a in range(3)],1)
        for h,(key,feature,name,initial) in enumerate([('P','q','fast','init'),('S','u','upper','slow')]):
            out=d[key+str(j)];q=d[feature+str(j)]
            if h:assert np.allclose(q[0],np.eye(49)[24])
            else:
                assert np.allclose(q[0,:,0,:37],np.eye(49)[24,:37])
                assert np.allclose(q[0,:,0,37:],d['S'+str(j)][0]-.5)
            if j!=2:
                w=np.tile(d[initial],(3,1,1)) if j<2 else d[name]
                assert np.allclose(out,np.clip(.5+np.einsum('tn...i,nji->tn...j',q,w),0,1))
            y=z.mean(2) if h else z
            e=((out.reshape(len(z),3,7,-1,12)-y.reshape(len(z),3,1,-1,12))**2).mean((3,4))
            for ids in ([slice(16),slice(-16,None)] if j==2 else [slice(None)]):
                for ex in r['data'][len(costs)]:
                    i,a,t=ex['i'],ex['source'],ex['t']
                    assert np.allclose(ex['truth'],y[i,a] if h else y[i,a,t])
                    assert np.array_equal(ex['pred'],out.reshape(len(z),3,7,-1,12)[i,a,:,t])
                costs.append(e[ids].mean(0))
    assert np.allclose(costs,r['source']) and np.allclose(np.mean(costs,1),r['cost'])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([861,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(6))
for i in range(4):print(i,a[i,1:,1:3].round(6),np.flatnonzero(d[:,i,1]<=0))
for i,j in [(8,0),(9,1),(10,2),(11,3)]:print(i,np.quantile((v[:,i,0]-v[:,j,0])[idx].mean(1),[.025,.975]))
print(np.mean([r['source'] for r in rows],0)[[0,1,2,3,8,9,10,11],:,0])
