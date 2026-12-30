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
const names=["Slow","Local","Fixed","Constant","Flat","Map","Scheduled"],phases=["36 · First choices","36 · Late choices","72 · First choices","72 · Late choices"]
options('scene',phases);options('sample',['First','Worst Slow']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i])
$('io').innerHTML='<p>Movement '+a.i+' · '+names[j]+' chose '+(a.choices[j]>0?'proposed':'reversed')+'. Best was '+(a.value>=0?'proposed':'reversed')+'. Regret '+F(a.loss[j])+'. Shifts are measured relative to the midpoint of both outcomes.</p>'+signals([['Goal weights',a.goal],['Proposed commands',a.cmd],...(j===6?[]:[['Predicted shifts',a.pred[j]]]),['Actual shifts',a.truth]])
let q=avg(R.map(r=>r.rates[i]))
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))+table(['Prior skill','Error','Direct fit'],[['Seven frames after first readings',F(q[0]),F(q[3])],['Eight before readings',F(q[5]),F(q[10])]])}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
