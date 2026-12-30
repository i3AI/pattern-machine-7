from run import *
rows=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    for l,n in enumerate([8,32]):
        size,probes=budget(n)
        info=r['data'][l];route=np.array(info['route'])
        target=np.array(info['target'])
        ok=route==target[:,None,None]
        assert np.allclose(info['late'],ok[:,64:].mean(1))
        assert np.allclose(info['paid'],.25+.75*(route>=0).mean(1))
        for phase in range(5):
            for a in range(7):
                assert info['delay'][phase][a]==next((i for i in range(93) if ok[phase,i:i+4,a].all()),96)
        ev=np.zeros((481,n,8))
        for t,(raw,x,sign,y,need,own) in enumerate(stream(k,n)):
            p,b=divmod(t,96)
            j=route[p,b]
            assert need==target[p] and own!=need
            recent=ev[t]-ev[max(0,t-24)]
            if t>=24:assert np.all(recent[:,0]==48)
            def best(z,i):
                good=(z[:,0]>=32)&(z[:,4+i]>2*np.sqrt(np.maximum(0,z[:,6+i])))
                return np.where(good,z[:,4+i]/np.maximum(1,z[:,0]),-1).argmax() if good.any() else -1
            w=recent[:,2:4]/(1+recent[:,1,None])
            g=(recent[:,0]>=8)&(abs(w[:,0])*np.sqrt(1+recent[:,1])>2)
            sl=np.where(g,abs(w[:,0]),-1).argmax() if g.any() else -1
            assert np.array_equal(j,[best(recent,0),best(recent,1),best(ev[t],0),sl,0,-1,need])
            q=np.arange(t*probes,(t+1)*probes)%n
            a=x[np.arange(probes),q,None]*sign[:probes]
            err=(y[:probes]-w[q]*a)**2
            d=y[:probes]**2-err
            ev[t+1]=ev[t]
            np.add.at(ev[t+1],q,np.c_[np.ones(probes),a[:,0]**2,a*y[:probes],d,d**2])
            out=x[probes:,j,None]*sign[probes:,None,:]*w[j]*(j>=0)[None,:,None]
            assert np.allclose(s[k,l,p,b],((out-y[probes:,None,:])**2).sum(0).T/size+err.sum(0)[:,None]/size)
            for ex in info['data'][p]:
                if ex['t']==b:
                    u=ex['u']
                    assert np.allclose(ex['raw'],raw[u]) and np.allclose(ex['p'],out[u-probes]) and np.allclose(ex['y'],y[u])
        m=s[k,l].mean(1)
        assert np.allclose(r['cost'][l*12:(l+1)*12],np.vstack((m[[0,1,3,4]].mean(0),m[:,0],m[:,1])))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([712,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
for l in range(2):
    j=12*l
    print('loss',v.mean(0)[j:j+7].round(4),'lower',a[j:j+7,:,1].round(4))
    for key in ('late','delay','paid'):
        print(key,np.mean([r['data'][l][key] for r in rows],0)[:,[0,1,2,3]].round(3))
    print('lost pooled',[(i,np.flatnonzero(d[:,j,i]<=0).tolist()) for i in (1,2,3,4,5)])
    print('slope lower vs Own Fixed Off',np.quantile((v[:,j,[1,4,5]]-v[:,j,3,None])[idx].mean(1),.025,axis=0))
    print('retirement failures',[(r['k'],r['data'][l]['late'][2][0]) for r in rows if r['data'][l]['late'][2][0]<.75])
