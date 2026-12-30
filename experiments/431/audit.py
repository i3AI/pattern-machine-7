from run import *
R=json.load(open(here/'results.json'))
for r in R:
 l=np.array(r['log']);x,y,states,phase,_,mat=world(r['seed']);z=y@mat
 assert phase[143]<15 and not set(states[:15])&set(states[15:26])
 z[144:]*=-1
 if r['seed']==43100:
  alt=discover(x[:144],z[:144]);assert np.allclose(alt[:2],r['maps'][:2])
 z[144:]*=-1
 assert np.allclose(np.array(r['warm']['x'])@r['warm']['w'],r['warm']['pred'])
 for k,v in enumerate(r['maps']):
  assert np.allclose(np.array(v).T@v,np.eye(8))
  assert np.isclose(sum(max(sum(a*a) for a in np.split(row,4)) for row in (mat@v).T)/8,r['purity'][k])
 scores=[]
 for ids in [range(15,26),range(26,31)]:
  parts=[l[l[:,0]==j] for j in ids]
  scores.append(np.stack([np.concatenate([v[k,2:] for v in parts]).mean(0) for k in (slice(0,1),slice(1,3),slice(3,None),slice(None))]))
 s,t=scores;assert np.allclose(s,r['score']) and np.allclose(t,r['ret'])
 e=s[1];a=t[2];tests=[all(e[0]<=.8*e[[1,2,4,5]]),e[0]<=1.5*e[3]+.01,a[0]<=1.5*a[3]+.01,s[3,0]<=.9*s[3,4]]
 assert tests==r['checks'] and all(tests)==r['passes'] and r['viable']==all(e[3]<=.7*e[[4,5]])
 for ex in r['examples']:
  i=ex['t']
  assert np.allclose(ex['target'],z[i,0])
  for j,parts in enumerate(ex['parts']):
   for v in parts:
    w=np.exp(-128*(np.array(v['prior'])-min(v['prior'])))
    assert np.allclose(w/w.sum(),v['alpha']) and np.allclose((w/w.sum())@v['experts'],v['prediction'])
   pred=np.concatenate([v['prediction'] for v in parts])
   assert np.allclose(ex['pred'][j],pred@np.array(r['maps'][j]).T if j<4 else pred)
  p=x[i-2:i].reshape(-1,9);b=z[i-2:i].reshape(-1,8)
  w=np.linalg.solve(p.T@p+len(p)*.001*np.eye(9),p.T@b)
  assert np.allclose(ex['pred'][5],x[i,0]@w)
for k in ['viable','pure','passes','checks']:print(k,np.sum([r[k] for r in R],0))
print([(r['seed'],r['purity'][0],r['checks']) for r in R if not r['passes'] or not r['pure']])
for k in ['purity','score','ret']:
 a=np.array([r[k] for r in R]);print(a.mean(0).round(6),a.std(0).round(6))
