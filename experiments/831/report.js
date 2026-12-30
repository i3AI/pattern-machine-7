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
const names=["Learned","Fixed","Shuffle","Pool","Flat","Wide"],phases=["Original ink · 24 channels · 4 ticks","Original ink · 24 channels · 1 ticks","Original ink · 24 channels · 2 ticks","Original code · 24 channels · 4 ticks","Original code · 24 channels · 1 ticks","Original code · 24 channels · 2 ticks","Original ink · 12 channels · 4 ticks","Original ink · 12 channels · 1 ticks","Original ink · 12 channels · 2 ticks","Original code · 12 channels · 4 ticks","Original code · 12 channels · 1 ticks","Original code · 12 channels · 2 ticks","New ink · 24 channels · 4 ticks","New ink · 24 channels · 1 ticks","New ink · 24 channels · 2 ticks","New code · 24 channels · 4 ticks","New code · 24 channels · 1 ticks","New code · 24 channels · 2 ticks"]
options('scene',phases);options('sample',['First','Worst for Learned']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j],edges=h=>a.edge[h].map(e=>e.filter(x=>x>=0).map(x=>x+1).join(' ')),l=edges(j<3?j:0),u=edges(j+3)
$('io').innerHTML='<p>Tick '+a.i+' · '+names[j]+' · '+a.h+' ticks ahead. Sensor numbers are in scrambled order. Charts scale separately.</p>'+signals([['Forecast',p],['Actual',a.truth]])+table(['Sensor','Short inputs','Long inputs','Forecast','Actual'],p.map((w,h)=>[h+1+a.lane*12,l[h],u[h],F(w),F(a.truth[h])]))+'<details><summary>Three raw frames and long forecast inputs</summary>'+table(['Tick','Raw values'],a.x.map((w,h)=>[a.i+h-2,V(w)]))+ (j<4?table(['Tick',j==3?'Pooled values':'Issued forecasts'],(j==3?a.pool:a.m[j]).map((w,h)=>[a.i+h-1,V(w)])):'Flat models use the raw frames.')+'</details>'
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['Stream',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
