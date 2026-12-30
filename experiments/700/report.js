const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

options('seed',Array.from({length:12},(_,i)=>'World '+i))

const R=DATA.rows,avg=a=>a[0].map((_,i)=>a.reduce((s,x)=>s+x[i],0)/a.length)
const names=['Change','Instant','Scramble','Supplied','Mean','Lower','Direct','Dense']
options('scene',['Eight witnesses','Partner only']);options('sample',['Changing','Invariant','Largest Change error']);options('lag',names);options('region',['Eight','Partner only'].flatMap(v=>['Brier','Regret','Changing Brier','Invariant Brier'].map(h=>v+' · '+h)))
function draw(){
let d=R[n('seed')],a=d.data[n('scene')][n('sample')],j=n('lag'),i=n('region'),[ix,mu,e,w]=a.details[j]
$('io').innerHTML='<p>Fraction of correct connections over 512 training blocks, from zero at the bottom to one at the top. Green shows Change, orange Instant and purple Scramble.</p><svg viewBox="0 0 520 110" role="img" aria-label="Measured wiring recovery">'+['#008576','#b85c33','#7750ad'].map((c,k)=>'<polyline stroke="'+c+'" stroke-width="2" fill="none" points="'+d.log.map((l,t)=>(t+4)+','+(105-100*l[k])).join(' ')+'"/>').join('')+'</svg><p>Output '+a.z[0]+' belongs to input '+d.perm[a.z[0]]+'. Actual sign '+a.answer+'. The target column is 1 for a positive sign and 0 otherwise.</p>'+table(['Method','Input','Tick 5 sign','Usual product','Probability of +1','Target','Choice','Regret'],names.map((v,l)=>{let [b,m]=a.details[l];return [v,b[0],a.now[b[0]],F(m[0]),F(a.p[l]),+(a.answer>0),a.act[l],F(a.loss[l])]}))+'<p>Measurements used by '+names[j]+' before tick five</p>'+table(['Witness','Input','Input readings','Output readings','Usual product','Evidence','Weight'],a.z.slice(1).map((z,t)=>[z,ix[t+1],a.x[ix[t+1]].join(' '),a.y[t].join(' '),F(mu[t+1]),F(e[t]),F(w[t])]))+'<details><summary>All inputs to the first decision for this block</summary>'+table(['Weight','Forecast sign mean','True answer'],a.goal.map((g,t)=>[F(g),F(a.allp[j][t]),a.truth[t]]))+'</details>'
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['World',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
