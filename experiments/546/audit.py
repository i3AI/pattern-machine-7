from run import *
rows=json.loads((here/'results.json').read_text())
stats=json.loads((here/'estimates.json').read_text())
def check(a,b):np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-11)
for key,val in estimate(rows).items():
    for x,y in zip(stats[key],val):check(x,y)
for r in rows:
    k,d=r['seed'],r['d']
    _,(init,E,bg,q,_,_,change)=prev.inputs(k,d)
    a=np.array(r['acts'])
    y=np.zeros((6,784));obs=y.copy()
    count=np.ones((2,8));num=1.1*np.stack([init,init*0])
    for t,g in enumerate(q):
        maps=num/(count[:,:,None]+.1)
        opt=np.concatenate([maps,-maps],1)+.8*obs[:2,None]
        chosen=((opt@g-.04)**2).argmin(1)
        check(chosen,a[t,:2])
        u=a[t]%8;sign=np.sign(15.5-a[t])*(a[t]!=16)*np.where(a[t]<8,1,-1)
        y=.8*y+change[t]*sign[:,None]*E[u]
        check(y@g,r['hits'][t])
        x=bg[t,1]+y-bg[t,0]
        for e in r['examples']:
            if e['t']==t:
                check(e['fields'][0],obs.reshape(-1,28,28))
                check(np.array(e['fields'][1])[:2].reshape(2,-1),opt[np.arange(2),chosen])
                check(e['fields'][2],(bg[t,1]+y).reshape(-1,28,28))
                check(e['fields'][3],y.reshape(-1,28,28))
        count*=.9;num*=.9
        for j in (0,1):
            count[j,u[j]]+=1
            num[j,u[j]]+=sign[j]*(x[j]-.8*obs[j])
        obs=x
    cost=[((np.array(r['hits'])[s]-.04)**2).mean(0) for s in periods]
    for j,g in enumerate(movies.split(k)[6:8]):
        v=np.array(r['values'])
        cost.extend(v[g].mean(0))
        for z in np.mean(np.array(r['probes'])[g[-32:]-128],0):
            cost.extend(np.c_[z,v[g[-32:],:,1:].mean(0)])
        cost.append(np.array(r['vis'])[(idx//96+k)%2==j].mean(0))
    for x,v in zip(r['cost'],cost):check(x,v)
    if d==6:continue
    Y=movies.world(k)
    for e in r['samples']:
        t=e['t'];check(e['target'],Y[[t+1,t+3]])
        check(e['x'],Y[t-1:t+1])
        for l,h in enumerate([1,3]):
            sl=slice(t-h-159,t-h+1)
            m=Y[sl,:7,:7]
            X=np.stack([np.roll(Y[sl],(i,j),(1,2))[:,:7,:7]-m for i in (-1,0,1) for j in (-1,0,1)]+[m-Y[sl.start-1:sl.stop-1,:7,:7]],-1)
            w=.9**(np.arange(159,-1,-1)[:,None,None]*.5)
            A=(X*w[...,None]).reshape(-1,10)
            B=((Y[t-159:t+1,:7,:7]-m)*w).flatten()
            coef=np.linalg.lstsq(np.vstack([A,np.sqrt(.1)*np.eye(10)]),np.r_[B,np.zeros(10)],rcond=None)[0]
            x,p=inputs_at(Y[t],Y[t-1])
            np.testing.assert_allclose((p[0,:,0]+x[0]@coef).clip(0,1),np.array(e['out'][l])[:7,:7].flatten(),atol=2e-6)
            check(np.mean((np.array(e['roll'][l])-Y[t+h])**2),r['values'][list(times).index(t)][l][1])
    if k==0:
        end=t+1
        check(dict(watch(np.concatenate([Y[:end],1-Y[end:end+10]]),set(),{t},[]))[t],e['out'])
print('24 trajectories, costs, estimates, 48 weighted patch fits, prefix and examples passed')

