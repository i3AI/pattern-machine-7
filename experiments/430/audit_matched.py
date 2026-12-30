from run import *
R=json.load(open(here/'matched.json'))
for r in R:
 l=np.array(r['log']);x,y,states,phase,*maps=world(r['seed'])
 assert len(set(states[15:26]))==11 and not set(states[:15])&set(states[15:26]) and set(states[:15])==set(states[26:])
 mat=np.array(r['matrix'])
 assert np.allclose(mat.T@mat,np.eye(8))
 assert np.all(l[:,2:6]<=[48,6,28,24])
 scores=[]
 for ids in [range(15,26),range(26,31)]:
  parts=[l[l[:,0]==j] for j in ids]
  scores.append(np.stack([np.concatenate([v[k,6:] for v in parts]).mean(0) for k in (slice(0,1),slice(1,3),slice(3,None),slice(None))]))
 s,t=scores;assert np.allclose(s,r['score']) and np.allclose(t,r['ret'])
 e=s[1];a=t[2];tests=[all(e[0]<=.8*e[[1,2,4,5]]),e[0]<=1.5*e[3]+.01,a[0]<=1.5*a[3]+.01,s[3,0]<=.9*s[3,2]]
 assert tests==r['checks'] and all(tests)==r['passes'] and r['viable']==all(e[3]<=.7*e[[2,4]])
 for ex in r['examples']:
  i=ex['t']
  assert np.allclose(ex['target'],y[i,0]@mat)
  for j,parts in enumerate(ex['parts']):
   for v in parts:
    w=np.exp(-128*(np.array(v['prior'])-min(v['prior'])))
    assert np.allclose(w/w.sum(),v['alpha']) and np.allclose((w/w.sum())@v['experts'],v['prediction'])
   pred=np.concatenate([v['prediction'] for v in parts])
   assert np.allclose(ex['pred'][j],pred@mat if j==3 else pred)
  for count in (2,8):
   p=x[i-count:i].reshape(-1,9);z=y[i-count:i].reshape(-1,8)@mat
   w=np.linalg.solve(p.T@p+len(p)*.001*np.eye(9),p.T@z)
   assert np.allclose(ex['pred'][4+(count==8)],x[i,0]@w)
for a,b in zip(R[:20],R[20:]):
 assert np.allclose(np.array(a['log'])[:,7:],np.array(b['log'])[:,7:])
for rows in [R[:20],R[20:]]:
 print('passes',sum(r['passes'] for r in rows),'viable',sum(r['viable'] for r in rows),np.sum([r['checks'] for r in rows],0))
 print([r['seed'] for r in rows if not r['passes']]);print('nonviable',[r['seed'] for r in rows if not r['viable']])
 print(np.mean([r['log'][-1][2:6] for r in rows],0))
 for k in ['score','ret']:
  s=np.array([r[k] for r in rows]);print(s.mean(0).round(5),s[:,1].std(0).round(5))
for r,original in zip(R,json.load(open(here/'results.json'))):
 assert np.array_equal(np.delete(np.array(r['log']),[4,8],axis=1),np.delete(np.array(original['log']),[4,8],axis=1))
