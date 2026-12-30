from run import *
rows=json.loads((here/'results.json').read_text());scores=np.load(here/'scores.npy')
late=[]
for k,row in enumerate(rows):
    r,(a,m,b),w,h,probe=world(k)
    actions=np.load(here/f'actions{k}.npy')
    tests=np.load(here/f'probe{k}.npy')
    assert np.allclose(tests.mean(1),row['upper']) and (actions[:,:,4]==0).all()
    states=np.zeros((256,5,6))
    start=0
    for l,n in enumerate([256,256,64,64]):
        i=l%2
        for e in row['data'][l]['probe']:
            j=e['t']
            assert np.allclose(e['x'],probe[i,j])
            y,z=outcome(probe[i,j],i,(a,m,b))
            assert np.allclose(y,e['y']) and np.allclose(z,e['z'])
            assert np.allclose(e['upper'][2],e['p'][0]) and np.allclose(tests[l,j],((np.array(e['upper'])-z)**2).mean(1))
        for t in range(n):
            if t%8==0:x,g,noise,perm=draw(r)
            f=t%8;act=actions[start+t]
            if i:
                p=states[:,:,:3];v=states[:,:,3:]
                push=.5*np.tanh(x[f,:,:,6:]@b)
                v1=.84*v-.18*p
                vel=v1[:,:,None]+push[:,None]
                pos=p[:,:,None]+vel
                y=np.concatenate([pos,vel],-1)
                nxt=y[np.arange(256)[:,None],np.arange(5),act]
                T=np.array([[.82,.84],[-.18,.84]])
                states=np.einsum('ij,abjc->abic',np.linalg.matrix_power(T,3),nxt.reshape(256,5,2,3)).reshape(256,5,6)
            else:
                result=(np.abs(x[f]@a)-np.sqrt(2/np.pi))@m/np.sqrt(1-2/np.pi)
                y=np.broadcast_to(result[:,None],(256,5,4,6))
            val=np.einsum('njac,nc->nja',y,g[f])
            loss=val.max(2)-np.take_along_axis(val,act[:,:,None],2)[:,:,0]
            assert np.allclose(loss.mean(0),scores[k,start+t])
            for e in row['data'][l]['cases']:
                if e['t']!=t:continue
                j=e['j']
                assert np.allclose(e['y'],y[j]) and np.allclose(loss[j],e['loss'])
                assert np.array_equal((np.array(e['p'])@g[f,j]).argmax(1),act[j])
                for ix in range(5):
                    yy,zz=outcome(np.array(e['x'][ix]),i,(a,m,b))
                    assert np.allclose(zz,e['z'][ix]) and np.allclose(yy,e['y'][ix])
        start+=n
        assert np.allclose(row['cost'][2*l],scores[k,start-40:start].mean(0))
    late.append([np.bincount(np.array(row['slots'])[p-5:p,0],minlength=3).argmax() for p in (32,64,72,80)])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([731,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
u=np.array([r['upper'] for r in rows]);s=np.array(json.loads((here/'upper.json').read_text()))
assert np.allclose(stats(u),s)
print(v.mean(0).round(5),u.mean(0).round(5),s[-1,:,1:3].round(5))
for i in [4,6]:
    print(i,a[i,:,1:3].round(5),np.quantile((v[:,i,0]-v[:,i-4,0])[idx].mean(1),.975),[np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,5)])
print(np.array(late))
