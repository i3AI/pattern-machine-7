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
const names=["Compose","Direct","Copy","Flip","Fee","Back"],phases=["Later · one change","Later · two changes","Early · one change","Early · two changes"]
options('scene',phases);options('sample',['First','Worst Compose regret']);options('lag',names);options('region',phases)
function draw(){
let r=R[n('seed')],a=r.data[n('scene')][n('sample')],i=n('region'),j=n('lag'),chosen=a.pick[j]
$('io').innerHTML='<p>After '+(8*a.i+8)+' choices. Bars scale separately.</p>'+table(['Contract','Weights','Fee','Prediction','Actual','Decision'],a.true.map((v,k)=>[k+1,V(a.a[k]),F(a.fee[k]),F(a.pred[j][k]),F(v),(chosen==k?'Chosen ':'')+(v==Math.max(...a.true)?'Best':'')]))+signals([['Predicted payouts',a.pred[j]],['True payouts',a.true]])+a.x.map((x,k)=>'<details><summary>Contract '+(k+1)+'</summary>'+signals([...x.flatMap((l,i)=>l.map((v,b)=>['Lever '+(i+1)+' panel '+(b+1),v])),['Weighted features',a.z[k]]])+'</details>').join('')+'<details><summary>Shared actor · first pull of batch</summary>'+signals(a.settings[0].map((x,k)=>['Option '+(k+1),x]).concat([['Predicted effects',a.acting[0][0]],['True effects',a.outcome[0]]]))+'</details>'
let v=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
