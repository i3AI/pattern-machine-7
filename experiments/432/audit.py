from run import *
R=json.load(open(here/'results.json'));purity=[]
for r in R:
 l=np.array(r['log']);x,z,states,phase,mat,ref=world(r['seed'])
 assert np.allclose(x[1:,0,1:],z[:-1,-1]) and not set(states[:15])&set(states[15:26])
 p=[]
 for i,h in enumerate(r['changes']):
  q=h['t'];assert q==(i+1)*64
  warm=h['warm'];assert np.allclose(np.array(warm['x'])@warm['w'],warm['pred'])
  if r['seed']==43200:
   old=[np.eye(8)]*2 if i==0 else [np.array(r['changes'][i-1]['maps'][j]) for j in [0,2]]
   maps,_=update(x[max(q-256,0):q],z[max(q-256,0):q],old)
   assert np.allclose(maps,np.array(h['maps'])[[0,2]])
  p.append([np.mean(np.max((mat@v).reshape(4,2,8).__pow__(2).sum(1),axis=0)/((mat@v)**2).sum(0)) for v in h['maps']])
 purity.append(p[-1])
 scores=[]
 for ids in [range(15,26),range(26,31)]:
  parts=[l[l[:,0]==j] for j in ids]
  scores.append(np.stack([np.concatenate([v[k,2:] for v in parts]).mean(0) for k in (slice(0,1),slice(1,3),slice(3,None),slice(None))]))
 s,t=scores;assert np.allclose(s,r['score']) and np.allclose(t,r['ret'])
 e=s[1];a=t[2];tests=[all(e[0]<=.9*e[[2,4]]),e[0]<=.95*e[5],e[0]<=1.25*e[3]+.01,a[0]<=1.25*a[3]+.01,s[3,0]<=.95*s[3,4]]
 assert tests==r['checks'] and all(tests)==r['passes'] and r['viable']==(e[3]<=.8*e[4] and e[3]<=.95*e[5]) and r['beats']==(e[0]<=.9*e[1])
 for ex in r['examples']:
  i=ex['t'];maps=r['changes'][ex['version']]['maps']
  assert np.allclose(ex['target'],z[i,0]) and np.allclose(ex['pred'][-1],ref[i,0])
  for j,parts in enumerate(ex['parts']):
   for v in parts:
    w=np.exp(-128*(np.array(v['prior'])-min(v['prior'])))
    assert np.allclose(w/w.sum(),v['alpha']) and np.allclose((w/w.sum())@v['experts'],v['prediction'])
   pred=np.concatenate([v['prediction'] for v in parts])
   assert np.allclose(ex['pred'][j],np.linalg.solve(np.array(maps[j]).T,pred) if j<4 else pred)
  a=x[i-2:i].reshape(-1,9);b=z[i-2:i].reshape(-1,8)
  assert np.allclose(ex['pred'][5],x[i,0]@np.linalg.solve(a.T@a+.128*np.eye(9),a.T@b))
print('purity',np.mean(purity,0))
for k in ['viable','beats','passes','checks']:print(k,np.sum([r[k] for r in R],0))
print([(r['seed'],r['viable'],r['checks']) for r in R if not r['passes'] or not r['viable']])
for k in ['score','ret']:
 a=np.array([r[k] for r in R]);print(a.mean(0).round(5),a[:,1].std(0).round(5))
