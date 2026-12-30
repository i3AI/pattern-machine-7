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
const names=["Select","Forced","Direct","Random","Offset","Known"],phases=["After ink · Ink · ordinary · choice","After ink · Ink · ordinary · error","After ink · Ink · distorted · choice","After ink · Ink · distorted · error","After ink · Prose · ordinary · choice","After ink · Prose · ordinary · error","After ink · Prose · distorted · choice","After ink · Prose · distorted · error","After both · Ink · ordinary · choice","After both · Ink · ordinary · error","After both · Ink · distorted · choice","After both · Ink · distorted · error","After both · Prose · ordinary · choice","After both · Prose · ordinary · error","After both · Prose · distorted · choice","After both · Prose · distorted · error"]
options('scene',phases);options('sample',['First query','Worst sheet for first method']);options('lag',names);options('region',phases)
function draw(){
let r=R[n('seed')],a=r.data[n('scene')][n('sample')],i=n('region'),j=n('lag'),v=R.map(x=>x.cost[i])
let best=x=>x.indexOf(Math.max(...x)),p=a.pred[j],metric=n('scene')%2
$('io').innerHTML='<p>Sheet '+(a.t+1)+' · channel '+(a.q+1)+' · '+names[j]+'. Selected movement group '+a.group.map(b=>'ABCDEF'[b]).join(', ')+'. Direct lookup for '+a.gate.map((v,b)=>v?'ABCDEF'[b]:'').filter(Boolean).join(', ')+'. Input in sensor order.</p>'+signals([['Initial view',a.x]])+table(['Plan','Prediction','Actual',metric?'Scored':'Decision'],a.p.map((w,k)=>[w.map(x=>'ABCDEF'[x]).join(' '),F(p[k]),F(a.true[k]),metric?(a.ok[k]?'Yes':'—'):(k==best(p)?'Chosen':'—')]))+'<p>For channel errors the example shows one channel from the selected sheet. Scores include every eligible channel.</p>'
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
