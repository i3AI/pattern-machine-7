from run import *
R=json.load(open(here/'results.json'));P=json.load(open(here.parent/'432/results.json'))
for r,o in zip(R,P):
 l=np.array(r['log']);x,z,states,phase,mat,ref=world(r['seed'])
 assert np.array_equal(l[:,7:],np.array(o['log'])[:,6:8])
 for h,f in zip(r['changes'],o['changes']):assert h['maps'][:4]==f['maps']
 scores=[]
 for ids in [range(15,26),range(26,31)]:
  parts=[l[l[:,0]==j] for j in ids]
  scores.append(np.stack([np.concatenate([v[k,2:] for v in parts]).mean(0) for k in (slice(0,1),slice(1,3),slice(3,None),slice(None))]))
 s,t=scores;assert np.allclose(s,r['score']) and np.allclose(t,r['ret'])
 e=s[1];a=t[2]
 for k in range(7):
  tests=[all(e[k]<=.9*e[[4,5]]),e[k]<=.95*e[6],e[k]<=1.25*e[3]+.01,a[k]<=1.25*a[3]+.01,s[3,k]<=.95*s[3,5]]
  assert tests==r['checks'][k] and all(tests)==r['gates'][k]
 assert r['viable']==(e[3]<=.8*e[5] and e[3]<=.95*e[6]) and np.array_equal(e[:4]<=.8*np.array(o['score'])[1,:4],r['beats'])
 for ex in r['examples']:
  i=ex['t'];maps=r['changes'][ex['version']]['maps'];p=np.array(ex['experts'])
  assert np.allclose(ex['target'],z[i,0]) and np.allclose(ex['prior']@p,ex['pred'][5])
  for j,v in enumerate(ex['trace']):
   loss=np.array(v['loss']);w=np.exp(-128*(loss-loss.min(0)));w/=w.sum(0)
   assert np.allclose(w,v['weights']) and np.allclose((w*(p@maps[j])).sum(0),np.array(ex['pred'][j])@maps[j])
  a=x[i-2:i].reshape(-1,9);b=z[i-2:i].reshape(-1,8)
  assert np.allclose(ex['pred'][6],x[i,0]@np.linalg.solve(a.T@a+.128*np.eye(9),a.T@b))
for k in ['viable','beats','gates','checks']:print(k,np.sum([r[k] for r in R],0))
for k in ['passes','early','viable']:print(k,[r['seed'] for r in R if not r[k]])
for k in ['score','ret']:
 a=np.array([r[k] for r in R]);print(a.mean(0).round(5),a[:,1].std(0).round(5))
