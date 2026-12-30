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
const names=["Relay","NoLeaf","NoRelay","Fixed","Short","Dense"],phases=["4 · Original · Target direction","4 · Original · All sensors","4 · Changed · Target direction","4 · Changed · All sensors","4 · Independent · Target direction","4 · Independent · All sensors","4 · Early change · Target direction","4 · Early change · All sensors","8 · Original · Target direction","8 · Original · All sensors","8 · Changed · Target direction","8 · Changed · All sensors","8 · Independent · Target direction","8 · Independent · All sensors","8 · Early change · Target direction","8 · Early change · All sensors"]
options('scene',phases);options('sample',['First query','Largest error for first method']);options('lag',names);options('region',phases)
function draw(){
let r=R[n('seed')],a=r.data[n('scene')][n('sample')],i=n('region'),j=n('lag'),v=R.map(x=>x.cost[i])
$('io').innerHTML='<p>Example '+(64*a.b+a.t+1)+' · '+names[j]+'. Bars scale independently.</p>'+table(['Station','Inputs','Sent','Reply after outcome'],a.x.map((x,k)=>[k+1,V(x),j<5?F(a.z[j][k]):'All inputs',j<5?F(a.down[j][k]):'—']))+(j<4?'<p>Relay sent '+F(a.a[j])+' and received '+F(a.reply[j])+' after the outcome.</p>':'')+signals([['Prediction',a.pred[j]],['Actual outcome',a.true],['Scored direction',a.axis]])+table(['Channel','Prediction','Truth'],a.true.map((t,k)=>[k+1,F(a.pred[j][k]),F(t)]))
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
