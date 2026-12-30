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
const names=['Back','Local','Random','Other','Wrong','Zero','Known','Replay','Direct','Full']
options('scene',['Two links','Six links']);options('sample',['First scene','Largest first-goal regret','Switch example']);options('lag',['First','Second']);options('region',['Two links','Six links'].flatMap(t=>['Regret','Squared error'].map(v=>t+' · '+v)))
function draw(){
let d=R[n('seed')],a=d.data[n('scene')][n('sample')],h=n('lag'),i=n('region'),v=a.target[h]
$('io').innerHTML='<p>In this scene Back requests sensor '+a.ix[0][0]+' for the first goal and '+a.ix[1][0]+' for the second. Sensors are numbered 0 to 15.</p>'+signals([['Goal at the far end',a.g[h]],['Importance at the input, including sign',a.w[h]]])+'<p>Context signs along the chain · '+a.c.map(c=>c.join(' ')).join(' / ')+'</p>'+table(['Method','Sensor','Measurement','Forecast','Answer','Choice','Regret'],names.map((name,j)=>{let u=a.ix[h][j],p=a.p[h][j];return [name,u<0?(u===-1?'none':'all'):u,u<0?'see below':F(a.x[u]),F(p),F(v),p>=0?'+':'−',F(Math.abs(v)-(p>=0?v:-v))]}))+'<details><summary>All values for checking the decision</summary>'+signals([['Complete input',a.x],['Complete output',a.y],['True coefficients',a.known[h]],['Direct coefficients',a.direct[h]]])+'</details>'
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+'<p>Replay ties Back. Differences below numerical precision can change its win count.</p>'+table(['World','Switch fraction',...names],values.map((v,j)=>[j,F(R[j].switch[Math.floor(i/2)]),...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
