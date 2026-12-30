from run import *
import copy
R=json.loads((here/'results.json').read_text())
P=json.loads((here/'baseline.json').read_text())
if (here.parent/'433/results.json').exists():
    assert P==[dict(seed=r['seed'],log=[a[:3] for a in r['log']]) for r in json.load(open(here.parent/'433/results.json'))]
for r,old in zip(R,P):
    l=np.array(r['log']);parts=np.split(l[:,2:],np.cumsum(r['sizes'])[:-1])
    s=np.array([a[-128:].mean(0) for a in parts]);z=s[2:]
    assert np.allclose(s,r['score']) and np.allclose([a[:16].mean(0) for a in parts],r['early'])
    prev=np.array(old['log']);delta=np.max(abs(prev[:,2]-parts[0][:,1]))
    ix=np.concatenate([np.where(prev[:,0]==j)[0][1:3] for j in range(15,26)])
    novel=parts[0][ix,:2].mean(0)
    assert delta==r['delta'] and np.allclose(novel,r['novel'])
    gates=[delta<=1e-10,novel[0]<=1.05*novel[1],all(z[:,1]<z[:,5]),all(z[:,0]<=1.2*s[:2,0]+.005),all(z[:,6]<=.98*z[:,8]),any((z[:,0]<=.99*z[:,1])&(z[:,0]<=.99*z[:,2])) and all(z[:,0]<=1.01*z[:,1]),all(z[:,3]<=1.05*z[:,1])]
    assert r['gates']==gates and all(gates)==r['passes']
    qe=np.array(r['question'])
    assert r['extra']==(any(qe[:,1]<=.95*qe[:,0]) and all(qe[:,1]<=1.02*qe[:,0]))
    for e in r['examples']:
        p=np.array(e['pred']);h=np.array(e['upper'])
        for j,c in enumerate(e['clocks']):
            w=np.array(c['alpha']);v=np.array(c['matrix'])
            assert np.allclose(w.sum(0),1)
            assert np.allclose(((np.array(c['candidates'])@v)*w).sum(0),(p[1] if j==0 else h[0])@v)
        for i,j,b in zip(range(3),[0,2,3],[h[0],e['lag'],-h[0]]):
            assert np.allclose(p[j],p[1]+np.array(e['gains'][i])*(b-p[1]))
        assert np.allclose(p[4],(h[0]+p[1])/2) and np.allclose(p[5],np.array(e['flat'])@e['weights'])
    if r['seed']!=43200:continue
    init,visits,_=stream(r['seed']);net=Machine(init);rows=[]
    for j,visit in enumerate(visits):
        q=[]
        for i,y in enumerate(visit):
            if i in (0,35,127,255):
                for cut in (0,3,8,27,63):
                    b=y.copy();b[cut:]=5-b[cut:]
                    p0,h0,*_=copy.deepcopy(net).block(b)
                    p1,h1,*_=copy.deepcopy(net).block(y)
                    assert np.array_equal(p0[:,:cut+1],p1[:,:cut+1])
                    assert np.array_equal(h0[:,:cut//8+1],h1[:,:cut//8+1])
            p,h,loss,x,yq,_=net.block(y)
            if i>=len(visit)-128:q.append(np.column_stack([x,yq]))
        rows.append(np.vstack(q))
    train,test=np.vstack(rows[:2]),np.vstack(rows[2:])
    for k,n in enumerate((9,17)):
        x=train[:,:n]
        w=np.linalg.lstsq(np.vstack([x,np.eye(n)*np.sqrt(.001*len(x))]),np.vstack([train[:,17:],np.zeros((n,8))]),rcond=None)[0]
        pred=test[:,:n]@w
        assert np.allclose(((pred-test[:,17:])**2).reshape(2,-1).mean(1),qe[:,k])
        for j,e in enumerate(r['queries']):assert np.allclose(e['pred'][k],pred[j*1024]) and np.allclose(e['target'],test[j*1024,17:])
for k in ['passes','gates','extra']:print(k,np.sum([r[k] for r in R],0))
for k in ['score','novel','question','counts','early']:
 a=np.array([r[k] for r in R]);print(k,a.mean(0).round(6))
 if k=='score':print('sd',a.std(0).round(5))
print('failed',[(r['seed'],np.flatnonzero(~np.array(r['gates'])).tolist()) for r in R if not r['passes']])
