from run import *
import pickle
rows=json.loads((here/'results.json').read_text());scores=np.load(here/'scores.npy')
for k,row in enumerate(rows):
    _,params,*_=world(k)
    rot,x,s,y,xx,ss,g=setup(k,params)
    assert np.allclose(rot.T@rot,np.eye(6))
    assert np.allclose(scores[k].mean(1),row['cost'])
    assert np.array_equal(scores[k,0,:,2:4],scores[k,2,:,2:4])
    if k<2:
        net,params,log=train(k)
        assert np.array_equal(log,np.load(here.parent/'732'/f'train{k}.npy'))
        old=pickle.dumps(net);model=Wiring(net)
        for t in range(256):
            if t%32==0:
                u=x[t,:6];d=np.eye(6)*1e-6
                fd=np.array([(model.body(s[t],u+e)-model.body(s[t],u-e))/2e-6 for e in d])
                assert np.allclose(fd,model.derivative(s[t],u),atol=1e-7)
            model.learn(x[t],s[t],y[t])
            if t in (15,255):
                p,mid,cmd=model.issue(xx,ss,rot)
                shifted=model.issue(xx,ss,-rot)[0]
                assert np.array_equal(np.delete(p,3,axis=1),np.delete(shifted,3,axis=1))
                for e in row['data'][int(t==255)]:assert np.allclose(e['p'],p[e['t']])
        assert pickle.dumps(net)==old
    motor=outcome(xx,0,params)[0]@rot
    truth=outcome(np.concatenate([ss,motor],-1),1,params)[1]
    val=np.einsum('nij,nj->ni',truth,g)
    for i,items in enumerate(row['data']):
        assert np.allclose(scores[k,2*i,:,7],val.max(1)-val[:,0])
        assert np.allclose(abs((val.max(1)[:,None]-val)[:,None,:]-scores[k,2*i,:,:,None]).min(2),0)
        for e in items:
            j=e['t'];p=np.array(e['p']);pick=(p@g[j]).argmax(1)
            assert np.array_equal(pick,e['pick']) and np.allclose(val[j].max()-val[j,pick],scores[k,2*i,j])
            assert np.allclose(e['x'],xx[j]) and np.allclose(e['y'],truth[j]) and np.allclose(e['motor'],motor[j])
            assert np.allclose(((p-truth[j])**2).mean((1,2)),scores[k,2*i+1,j])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([733,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0).round(5))
for i in (0,2):
    print(a[i,:,1:3].round(5),[np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,8)])
