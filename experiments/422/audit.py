import numpy as np,json
R=json.load(open('results.json'));rates=[]
for r in R:
 l=np.array(r['log']);c=l[:,:2];t=l[:,2:4];a=l[:,13:15];b=l[:,15:17];s=l[:,17:]
 i=np.arange(len(l));j=np.arange(2);k=l[:,8:12].astype(int)
 assert np.isin(k,[0,1]).all() and (k[:,3]==i%2).all()
 def send(p):return np.where(j==p[:,None],b,a)
 pred=np.stack([send(p) for p in k.T]+[s,a,b,send(((a-t)**2-(b-t)**2).argmax(1))],1)
 score=((pred-t[:,None])**2).mean(0)
 gates=(score<=.9*np.minimum(score[2],score[3])).all(1)&(score.sum(1)<=.9*score[4].sum())
 assert np.allclose(score,r['score']) and (gates[:2]==[r['passes'],r['simple']]).all() and r['beats']==(score[0].sum()<=.95*score[1].sum())
 for m,bids in enumerate([l[:,4:6],l[:,6:8],c**2]):
  ok=bids[i,k[:,m]]==bids.max(1)
  assert (ok|(l[:,12]==1 if m==0 else False)).all()
  if m==2:continue
  val=bids/c**2
  change=((a-t)/c)**2
  if m==0:change=np.where(j==k[:,0,None],change-((b-t)/c)**2,val)
  assert (val[0]==0).all() and np.allclose(val[1:],(val*15+change)[:-1]/16)
 for e in r['examples']:
  q=e['t']-10240
  assert np.allclose(e['pred'],pred[q]) and np.allclose(e['target'],t[q])
  for d in j:
   assert np.allclose([np.dot(x,w) for x,w in zip(e['inputs'][d],r['weights'][d])],[b[q,d],s[q,d]])
 rates.append([(k[(i>=256)&mask]==(i//256%2)[:,None][(i>=256)&mask]).mean(0) for mask in [i%256<16,i%256>=64]])
print(np.mean(rates,0))
for key in ['passes','simple','beats']:print(key,sum(r[key] for r in R),[r['seed'] for r in R if not r[key]])
x=np.array([r['score'] for r in R]);print(x.mean(0),x.sum(2).std(0))
