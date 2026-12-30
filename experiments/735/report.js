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
const names=["Contribution","Select","Precision","Equal","Joint","Known"],labels=["Whole stream","Both at least 30%","One above 70%"]
options('scene',labels);options('sample',['First example','Largest Contribution regret']);options('lag',Array.from({length:8},(_,i)=>i+1));options('region',labels.flatMap(v=>['Executed regret','Independent regret','Independent error'].map(s=>v+' · '+s)))
function draw(){
let r=R[n('seed')],a=r.data[n('scene')][n('sample')],i=n('region'),j=n('lag'),b=a.probe
$('io').innerHTML='<p>Decision '+a.t+'. Forecasts refer to option '+(j+1)+'. The choice uses all eight options.</p>'+signals([['Machine settings',a.x[j]],['Goal weights',a.g]])+table(['Method','Initial state','Forecast','True final state','Choice','Regret'],names.map((s,k)=>[s,V(a.state[k]),V(a.p[k][j]),V(a.y[k][j]),a.pick[k]+1,F(a.loss[k])]))+signals(a.old.map((p,k)=>['Memory '+(k+1)+' predicted readings',p[j]]))+'<h3>Measured weights over time</h3><p>Black shows machine A’s physical share. Colors show the three reader weights. The vertical line marks the example. Reader numbers do not imply physical identities.</p><svg viewBox="0 0 512 110" width="100%">'+[r.alpha,...[0,1,2].map(k=>r.weights.map(t=>t[0][k]))].map((v,k)=>'<polyline fill="none" stroke="'+['#222','#bb5522','#169066','#385abc'][k]+'" points="'+v.map((s,t)=>t+','+(105-100*s)).join(' ')+'"/>').join('')+'<path stroke="gray" d="M'+a.t+' 0v110"/></svg>'+table(['Reader','Forecast for selected option','Weight'],a.parts.map((v,k)=>[1+k,V(v[j]),F(a.weights[0][k])]))+'<details><summary>Independent test on the same decision</summary>'+signals([['Initial state',b.state],['Settings',b.x[j]],['Weights',b.g],['True final state',b.y[j]]])+table(['Method','Forecast','Choice'],names.map((s,k)=>[s,V(b.p[k][j]),b.pick[k]+1]))+'</details>'
let v=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
