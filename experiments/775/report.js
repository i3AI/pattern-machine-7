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
const names=["Return","Shift","Silent","Cut","Split"],phases=["4 · Original · Target direction","4 · Original · All sensors","4 · Reversed · Target direction","4 · Reversed · All sensors","4 · Independent · Target direction","4 · Independent · All sensors","4 · Early reversal · Target direction","4 · Early reversal · All sensors","64 · Original · Target direction","64 · Original · All sensors","64 · Reversed · Target direction","64 · Reversed · All sensors","64 · Independent · Target direction","64 · Independent · All sensors","64 · Early reversal · Target direction","64 · Early reversal · All sensors"]
options('scene',phases);options('sample',['First query','Largest error for first method']);options('lag',names);options('region',phases)
function grid(x){return '<svg role="img" aria-label="Recorded values" width="196" viewBox="0 0 16 '+x.length+'">'+x.map((row,i)=>row.map((v,j)=>'<rect y="'+i+'" x="'+j+'" width="1" height="1" fill="rgb('+Array(3).fill(Math.round(255*(1-v))).join(',')+')"><title>'+v.toFixed(3)+'</title></rect>').join('')).join('')+'</svg>'}
function draw(){
let r=R[n('seed')],a=r.data[n('scene')][n('sample')],i=n('region'),j=n('lag'),v=R.map(x=>x.cost[i])
$('io').innerHTML='<p>Station '+(a.i+1)+', tick '+(64*a.b+a.t+1)+' · '+names[j]+'</p>'+signals([['Local readings',a.x],['Left neighbor',a.left],['Prediction',a.pred[j]],['Next readings',a.true]])+(j<3?'<p>Received number '+F(a.sender[j].reduce((s,x,k)=>s+x*a.left[k],0))+'. Reply from the right after outcomes arrive '+F(a.reply[j])+'.</p>'+signals([['Outgoing weights',a.dirs[j][0]],['Incoming correction weights',a.dirs[j][1]]]):'')+table(['Sensor','Prediction','Truth'],a.true.map((t,k)=>[k+1,F(a.pred[j][k]),F(t)]))
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
