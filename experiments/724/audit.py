from run import *
rows=json.loads((here/'results.json').read_text())
scores=np.load(here/'scores.npy')
def fit(x,y):return np.linalg.solve(x.T@x+.01*np.eye(x.shape[1]),x.T@y)
for k,row in enumerate(rows):
    for l,L in enumerate([12,48]):
        delay,x,g,y,noise,explore=world(k,L)
        assert np.allclose(y,x@np.linalg.lstsq(x[0:2].reshape(-1,12),y[0:2].reshape(-1,2),rcond=None)[0])
        val=(y*g[:,None]).sum(2)
        regrets=val.max(1)[:,None]-val
        s=scores[k,l]
        pick=abs(regrets[:,:,None]-s[:,None]).argmin(1)
        assert np.allclose(np.take_along_axis(regrets,pick,1),s)
        ts=np.arange(2048);rand=(ts<256)|((ts>=512)&(ts<768))
        assert (pick[rand]==explore[rand,None]).all()
        for h,mask in enumerate([(ts>=256)&(ts<512),(ts>=768)&(ts<1024)&(ts%4!=0),(ts>=1024)&(ts%4==0),(ts>=1024)&(ts%4!=0)]):
            assert np.allclose(row['cost'][4*l+h],s[mask].mean(0))
        for e in row['data'][l]:
            t=e['t']
            assert np.allclose(e['x'],x[t]) and np.allclose(e['y'],y[t])
            assert np.array_equal(np.argmax(np.array(e['p'])@g[t],1),pick[t]) and np.array_equal(e['pick'],pick[t])
            if t>512+delay:assert np.allclose(e['received'],y[t-delay,pick[t-delay],1]+noise[t-delay,1])
        for j in range(6):
            a=x[ts,pick[:,j]];z=y[ts,pick[:,j]]+noise
            pub=np.zeros((2048,1))
            for t in range(0,2048,16):
                f=fit(a[:t],z[:t,0]);pub[t:t+16,0]=a[t:t+16]@f
                cases=[e for e in row['data'][l] if e['t']//16==t//16]
                if not cases and not(t==2032 and j<2):continue
                hist=pub if j==1 else a
                ticks=np.arange(512+delay,t)
                target=z[ticks-delay,1]
                if j<2:
                    w=[];gain=[]
                    for h in range(1,L+1):
                        m=hist[ticks-h];r=fit(m,target)
                        w.append(r);gain.append(target@(m@r))
                    h=int(np.argmax(gain))
                    b=w[h] if j==0 else f*w[h][0]
                    if t==2032:assert row['lags'][l][1+j]==h+1
                elif j in [2,3]:b=fit(hist[ticks-(1 if j==2 else delay)],target)
                elif j==4:
                    m=hist[ticks[:,None]-np.arange(1,L+1)].reshape(len(ticks),12*L)
                    b=fit(m,target).reshape(L,12).sum(0)
                else:b=f*0
                for e in cases:assert np.allclose(x[e['t']]@np.column_stack([f,b]),e['p'][j],atol=1e-6)
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([724,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0).round(6))
for i in [3,7]:
    print(a[i,:,1:3].round(6),np.quantile((v[:,i-1,0]-v[:,i-3,0])[idx].mean(1),.975))
    print([np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,6)])
print(np.array([r['lags'] for r in rows]).reshape(12,6))
