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
const names=['Feedback','Sensory','Scramble','Pool','Delay','Direct','Rank']
options('scene',['After A','After B'].flatMap(x=>['A','B','Mixed'].map(v=>x+' · '+v)));options('sample',['First','Worst Feedback regret']);options('lag',names);options('region',["After A · A regret","After A · B regret","After A · Mixed regret","After A · Control error","After A · Immediate error","After B · A regret","After B · B regret","After B · Mixed regret","After B · Control error","After B · Immediate error"])
function draw(){
let r=R[n('seed')],a=r.data[n('scene')][n('sample')],i=n('region'),j=n('lag')
let best=x=>x.indexOf(Math.max(...x))
$('io').innerHTML='<p>Trial '+(a.j+1)+'. Bars show recorded values, scaled separately. The first six outputs are immediate readings followed by the 24 individual effects.</p>'+signals(a.x.map((v,k)=>['Panel '+(k+1),v]).concat([['Message for '+names[j],a.msg[j]],['Prediction',a.out[j]],['Correct readings and effects',a.target]]))+table(['Mixture','Predicted','True','Choice'],a.true.map((v,k)=>[k+1,F(a.pred[j][k]),F(v),(best(a.pred[j])==k?'Chosen ':'')+(best(a.true)==k?'Best':'')]))+'<details><summary>72 incoming forecasts and eight mixtures</summary>'+signals([['Forecasts',a.z],...a.menu.map((x,k)=>['Mixture '+(k+1),x])])+'</details>'
let v=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
