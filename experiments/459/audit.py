from run import *
R=json.loads((here/'results.json').read_text())
prev=json.loads((here.parent/'458/results.json').read_text())
assert [z['seed'] for z in R]==list(range(45900,45920))
for z,old in zip(R,prev):
    seed=z['seed']
    e,b,o,w,encode,maps,table=setup(seed,old)
    data=samples(seed-100)[-1]
    for j,l in enumerate([0,1,1]):
        x,a,_,_=data[l][1];ww=train(x,a)
        p=np.array(old['methods'][0]['p'][l])
        c=read(projected_bank(x,ww,p),old['methods'][0]['q']).astype(float)
        if j==2:c=np.hstack((c,x))
        for k,m in enumerate(maps[j]):
            h=bias(c[:-1][a==k])
            assert np.allclose((h.T@h+.001*len(h)*np.eye(h.shape[1]))@m,h.T@c[1:][a==k])
    x,acts,photos,targets=trials(seed,e,b,o)
    gallery=encode(photos);assert np.array_equal(gallery,z['gallery'])
    acc=[];mse=[]
    for n,row,(goal,pic) in zip([1,4],z['out'],targets):
        rooms=np.array(row['rooms']);err=np.array(row['err'])
        s=np.repeat(np.arange(24),81)
        for k in acts[:,:n].T:s=e[s,k]
        assert np.array_equal(goal,s) and np.array_equal(s,row['goal'])
        acc.append((rooms==s[:,None]).mean(0));mse.append(err.mean(0))
        for ex in row['examples']:
            i=ex['i'];c=encode(x[i:i+1])[0]
            assert np.array_equal(c,ex['code']) and np.array_equal(x[i],ex['x'])
            assert np.array_equal(ex['actions'],acts[i,:n])
            y=[c,c,np.r_[c,x[i]],c,c,x[i],c]
            for k in acts[i,:n]:
                for j in [0,1,2,4]:
                    y[j]=np.r_[y[j],1]@maps[j%4][2-k if j==4 else k]
                y[5]=y[5]@w[k];y[6]=table.step(y[6][None],k)[0]
            assert np.allclose(y[5],ex['raw']) and np.allclose(y[2][24:],ex['detail'])
            y[5]=encode(y[5][None])[0];y[2]=y[2][:24]
            t=encode(pic[i:i+1])[0]
            assert np.array_equal(t,ex['target']) and np.allclose(y,ex['outputs'])
            assert np.allclose(((np.stack(y)-t)**2).mean(1),err[i])
            assert np.array_equal(closest(np.stack(ex['outputs']),gallery),rooms[i])
    acc=np.array(acc);mse=np.array(mse)
    assert np.array_equal(acc,z['acc']) and np.array_equal(mse,z['mse'])
    for j,key in [(0,'passes'),(6,'lookup')]:
        assert np.all(gate(acc,mse,j))==z[key]
    assert (min(acc[:,5])>=.8)==z['viable']
    print(seed,z['unique'],acc[:,0].round(3),acc[1,[5,6]].round(3),np.where(~np.array(gate(acc,mse,0)).all(1))[0])
for k in ['acc','mse','initial','unique','passes','lookup','viable']:
    x=np.array([z[k] for z in R]);print(k,x.mean(0),x.std(0))
A=np.array([z['acc'] for z in R])
print('advantages',((A[:,:,[2,6]]-A[:,:,[0]])>=.1).sum(0))
