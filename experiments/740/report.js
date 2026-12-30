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
const names=['Mix','Learned','Fresh','Equal','Forward','Told'],stages=['Stable','Changed'].flatMap(v=>['First 512','Last 512'].map(t=>v+' · '+t))
options('scene',stages);options('sample',['First menu','Worst Mix menu']);options('lag',Array.from({length:8},(_,i)=>i+1));options('region',stages.flatMap(s=>['Regret','Trajectory error'].map(t=>s+' · '+t)))
function draw(){
let r=R[n('seed')],a=r.data[n('scene')][n('sample')],i=n('region'),j=n('lag')
$('io').innerHTML='<p>Menu '+a.j+'. Forecasts below refer to option '+(j+1)+'.</p>'+signals([['Settings',a.x[j]],['Gauge weights',a.g],['Time weights · steps 0–47',a.t]])+table(['Method','Value','Choice','Regret'],[...names.map((s,k)=>[s,F(a.out[k][j]),a.pick[k]+1,F(a.loss[k])]),['True value',F(a.val[j]),a.val.indexOf(Math.max(...a.val))+1,'0']])+'<h3>Weighted gauge change over 48 steps</h3><p>Bar heights scale separately in each row. Numbers below show the measured values.</p>'+signals([['True contribution',a.target[j]],...names.map((s,k)=>[s,a.curve[k][j]])])
let log=r.logs[Math.floor(n('scene')/2)],block=Math.floor(a.j/128),step=a.j%128
$('io').innerHTML+='<h3>Weight on Learned · eight successive blocks of 128 decisions</h3>'+bars(log.weights)+'<p>'+V(log.weights)+'</p><p>Block '+(block+1)+' used the preceding block to set its weight. Below is the current reading after the chosen action, including earlier vibrations.</p>'+signals([['Learned total',log.totals[block+1][step][0]],['Fresh total',log.totals[block+1][step][1]],['Measured total',log.y[128+a.j]]])
let v=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
