from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy');G=[]
for k,r in enumerate(rows):
    _,tests,order,pos,_=scene(k,8);shifts=actions(k,8)[3]
    raw=np.load(here/f'raw{k}.npy');st=np.load(here/f'state{k}.npy')
    G.append((st[:,:,:,64]==(order<8)).all(2));cursor=0;test=0
    def check(b,x,p,q,T,practice):
        A=b[:,:,4:8].astype(int);ix=np.arange(len(x))
        assert (np.diff(np.sort(A,2),axis=2)>0).all() and np.array_equal(b[:,:,8:12],x[ix[:,None,None],A])
        pred=b[:,:,12:];pick=pred.argmax(2);pick[:,5]=0
        if practice:pick[:,1]=0
        e=T.max(1)[:,None]-T[ix[:,None],pick]
        assert np.allclose(e.mean(0),s[k,test])
        for o,i in zip(r['data'][test],[0,e[:,0].argmax()]):
            assert i==o['t'] and np.array_equal(pred[i],o['pred']) and np.array_equal(T[i],o['true'])
            assert np.array_equal(pick[i],o['pick']) and np.array_equal(A[i],o['a'])
    for j,job in enumerate(jobs(k)):
        S,i,base,x,p,q,T,opt,mask,noise=job
        b=raw[cursor:cursor+512];cursor+=512
        for h in (0,1):
            c=b[:,h,12:].argmax(1) if h==0 else np.zeros(512,int)
            keys,X,Y=trace(job,c,b[:,h,4:8].astype(int),order,pos,shifts)
            assert np.array_equal(keys.reshape(-1,6),p[np.arange(512),c])
            assert (np.isfinite(X[::6]).sum(1)==4).all() and (np.isfinite(Y).sum(1)==24).all()
            assert np.array_equal(X.reshape(-1,6,64)[:,1:],Y.reshape(-1,6,64)[:,:-1],equal_nan=True)
            final=Y[5::6][np.arange(512),q]
            m=(mask[:,5]==q[:,None]);seen=m.any(1)
            assert np.allclose(final[seen],(T[np.arange(512),c]+(noise[:,5]*m).sum(1)).clip(0,1)[seen])
        if j%4==3:
            check(b,x,p,q,T,True);test+=1
            for tx,tp,tq,y,_ in tests:
                check(raw[cursor:cursor+128],tx,tp,tq,y[np.arange(128),:,tq],False)
                test+=1;cursor+=128
    assert len(raw)==cursor
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([799,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print('groups',np.sum(G,0));print(v.mean(0).round(5));print(a[:,1:,1:3].round(5))
for i in [0,3,4,5]:print(i,[np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,6)])
print('ink change',np.quantile((s[:,4,0]-s[:,1,0])[idx].mean(1),[.025,.975]))
