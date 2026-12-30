from run import *
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
rows=json.loads((here/'results.json').read_text())
for r in rows:
    k=r['seed'];bank,scenes=world(k)
    check(bank,r['bank'])
    train,_=base.world(k)
    train[576:]=0
    check(next(base.stream(train[:579],k))[2][1,0],bank)
    for j,(y,obs,start,mask,moves) in enumerate(scenes):
        assert mask.sum()==8
        check(y[0,:start],y[1,:start]);check(obs[:,:start],y[:,:start]);check(obs[:,start+4:],y[:,start+4:])
        check(obs[:,start:start+4,:,mask],0);check(obs[:,:,:,~mask],y[:,:,:,~mask])
        for m in range(2):
            by=[]
            for t in start+np.array([1,2,3,-2,6]):
                p,info=forecast(obs[m,t-5:t+1],bank)
                err=(p-y[m,t+1])**2
                by.append(np.stack([err[:,:,mask].mean((1,2)),err[:,:,~mask].mean((1,2)),err.mean((1,2))]))
            z=r['scenes'][j][m]
            check(z['cost'],[np.mean(by[:2],0)[0],by[2][0],np.mean(by[:3],0)[1],np.mean(by[3:],0)[2]])
            check(z['power'],(y[m,start+2:start+4,:,mask]**2).mean())
    check(r['cost'],np.mean([[u['cost'] for u in a] for a in r['scenes']],0).reshape(8,7))
    check(r['power'],np.mean([[u['power'] for u in a] for a in r['scenes']],0))
    for e in r['samples']:
        t=e['t'];m=e['turned'];y,obs,a,mask,_=scenes[e['scene']]
        check(mask,e['mask']);check(e['target'],y[m,t+1])
        v=obs[m,t-5:t+1];check(e['history'],v)
        p,info=forecast(v,bank)
        check(p,e['out']);check(((p-y[m,t+1])**2).mean((1,2)),e['cost'])
        for name,val in info.items():check(e['info'][name],val)
        for frame,tag in [(0,'past'),(4,'now')]:
            X=np.stack([np.roll(v[frame],dir,axis=(0,1)) for dir in directions],2)
            err=(X@bank.T-v[frame+1,:,:,None])**2
            scores=sum(np.roll(err,(i,j),axis=(0,1)) for i in range(-3,4) for j in range(-3,4))
            assert (((scores-scores.min(2,keepdims=True))<1e-9)&(bank.argmax(1)==info[tag][:,:,None])).any(2).all()
        Y=np.argwhere(v[5]>0);curr=info['now'][tuple(Y.T)]
        keys=info['past'][tuple(((Y-4*directions[curr])%28).T)]
        for j,point in enumerate(np.argwhere(v[1]>0)):
            old=info['past'][tuple(point)]
            nearby=np.max(abs((Y-point-4*directions[old]+14)%28-14),axis=1)<=6
            for i,sel in enumerate([nearby&(keys==old),nearby,nearby&((keys+1)%9==old)]):
                scores=np.bincount(curr[sel],weights=v[5][tuple(Y[sel].T)],minlength=9)
                choice=info['picks'][i,j]
                if scores.max()==0:assert choice==old
                else:check(scores[choice],scores.max())
s=json.loads((here/'estimates.json').read_text())
idx=np.random.default_rng([526,2]).integers(0,12,(50000,12))
c=np.array([r['cost'] for r in rows]);check(s['cost'],c.mean(0))
check(s['recovered'],100*(1-c[:,[0,4]]/np.array([r['power'] for r in rows])[:,:,None]).mean(0))
for i,j in np.ndindex(8,7):
    v=c[:,i,j];a=v-c[:,i,0]
    for key,d in [('absolute',a),('effects',100*a/v)]:
        check(s[key][i][j],[d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),sum(d>0),min(d),d.argmin()])
print('verified masks, frozen library, timing, independent votes, examples and paired estimates')
