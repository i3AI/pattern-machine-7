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
const names=["Peer","Local","Global","Near","Wrong","Raw"],phases=["Both settled periods","First grouping · settled","New grouping · settled","First 16 chunks after change"]
options('scene',phases);options('sample',['First','Worst for Peer']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j]
$('io').innerHTML='<p>Chunk '+(a.i+1)+' · tick '+(a.t+17)+' · missing report at sensor '+(a.j+1)+' · '+names[j]+'. Forecast '+F(p[a.j])+' · actual '+F(a.truth[a.j])+'. Separate scales.</p>'+signals([['Forecast across sensors',p],['Actual four ticks later',a.truth]])+table(['Model','Estimated relative error','Weight','Forecast for this sensor'],a.forecasts.map((x,h)=>[h+1,F(a.scores[j][h]),F(a.w[j][h]),F(x)]))+'<details><summary>Inputs and communication</summary>'+table(['Recent frame','Readings'],a.x.map((x,h)=>[a.t+15+h,V(x)]))+table(['Sensor','Peer coefficient','Report','Raw summary'],a.msg.map((x,h)=>[h+1,F(a.edges[h]),a.seen[h]?V(x):'Missing',V(a.raw[h])]))+'</details>'
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['Stream',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
