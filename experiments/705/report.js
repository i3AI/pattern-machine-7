const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','Slice'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

options('seed',Array.from({length:12},(_,i)=>'Slice '+i))

const R=DATA.rows,avg=a=>a[0].map((_,i)=>a.reduce((s,x)=>s+x[i],0)/a.length)
const names=['Chain','Other','Random','Coeff','Variance','Base','Direct','Separate','All']
options('scene',['Python','Image scans']);options('sample',['First block','Largest first-goal regret']);options('lag',['First','Second']);options('region',['Python','Image scans'].flatMap(t=>['Regret','Squared error'].map(v=>t+' · '+v)))
function draw(){
let d=R[n('seed')],a=d.data[n('scene')][n('sample')],h=n('lag'),i=n('region'),v=a.target[h]
let priority=a.cov[h].map((x,j)=>Math.abs(x)/Math.sqrt(a.var[j]))
$('io').innerHTML='<p>Block '+a.t+', position '+a.j+'. Chain requests channel '+a.ix[0][0]+' for goal one and '+a.ix[1][0]+' for goal two. Channels run from 0 to 7. Charts use separate scales.</p>'+signals([['Last complete reading',a.h],['Current goal weights',a.g[h]],['Priority for each measurement',priority]])+table(['Method','Channel','Reading','Forecast','Actual change score','Choice','Regret'],names.map((name,j)=>{let u=a.ix[h][j],p=a.p[h][j];return [name,u<0?(u===-1?'none':'all'):u,u<0?'—':F(a.x[u]),F(p),F(v),p>=0?'+':'−',F(Math.abs(v)-(p>=0?v:-v))]}))+'<details><summary>See all readings after the choice</summary>'+signals([['Predicted next reading',a.pred],['Next reading',a.x],['Middle reading',a.m],['Final reading',a.z],['Goal weights passed backward',a.u[h]]])+'</details>'
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+'<h3>First 16 blocks back</h3>'+table(names,[avg(R.map(x=>x.early[i])).map(F)])+'<h3>Whole return by slice</h3>'+table(['Slice',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
