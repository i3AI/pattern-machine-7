from run import *
R=json.load(open(here/'results.json'))
for r in R:
 l=np.array(r['log']);assert np.array_equal(l[:-1,5:8],l[1:,2:5])
 phases=[l[l[:,0]==p] for p in range(2,12)]
 s=np.stack([np.concatenate([p[q,8:] for p in phases]).mean(0) for q in [slice(1,4),slice(-8,None),slice(None),slice(None,1)]])
 e,t,u,_=s
 assert np.allclose(r['score'],s) and r['viable']==(e[3]<=.95*e[5]) and r['beats']==(u[0]<=.9*u[1])
 for j in range(6):assert r['gates'][j]==(e[j]<=.95*e[5] and t[j]<=1.05*t[3]+.005 and u[j]<=.97*min(u[2],u[4]))
 x,y,phase,label,coin=stream(r['seed'],r['kind'])
 for v in r['examples']:
  i=v['t']
  assert np.allclose(np.array(v['x'])@np.array(v['weights']),v['pred']) and np.allclose(v['target'],y[i,0])
  assert np.allclose((x[i].T@y[i]).ravel()/256,v['signal'])
  assert np.argmin(((np.array(v['centers'])-v['signal'])**2).sum(1))==l[i,5]
 if r['seed']==42800:
  net=Network(9,8);stop=phases[1][0,0];cut=r["examples"][2]["t"]
  y[cut:]*=-1
  for i in range(cut+1):
   p=net.predict(x[i],label[i])
   if i==cut:assert np.allclose(p[0],r['examples'][2]['pred']) if r['examples'][2]['t']==cut else np.array_equal(net.select[:3],l[i,2:5])
   else:assert np.allclose(((p-y[i,:,None])**2).mean((0,2)),l[i,8:])
   net.learn(x[i],y[i],coin[i])
for kind in ('motor','text'):
 a=[r for r in R if r['kind']==kind];print(kind)
 for key in ['gates','viable','beats']:print(key,np.sum([r[key] for r in a],0))
 print([r['seed'] for r in a if not r['passes']])
 print(np.mean([r['accuracy'] for r in a],0))
 s=np.array([r['score'] for r in a]);print(s.mean(0).round(5),s[:,2].std(0).round(5))
