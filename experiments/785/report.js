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
const names=["Site","First","Latest","Mean","Flat"],phases=["First ink · 1 ahead","First ink · 2 ahead","First ink · 4 ahead","First prose · 1 ahead","First prose · 2 ahead","First prose · 4 ahead","Ink return · 1 ahead","Ink return · 2 ahead","Ink return · 4 ahead","Prose return · 1 ahead","Prose return · 2 ahead","Prose return · 4 ahead","Final ink · 1 ahead","Final ink · 2 ahead","Final ink · 4 ahead"]
options('scene',phases);options('sample',['First query','Largest error for first method']);options('lag',names);options('region',phases)
function draw(){
let r=R[n('seed')],a=r.data[n('scene')][n('sample')],i=n('region'),j=n('lag'),v=R.map(x=>x.cost[i])
let pay=(w,y)=>w.reduce((s,c,h)=>s+c*y[h],0)
$('io').innerHTML='<p>Tick '+(a.t+1)+' · '+names[j]+' · last two sets of observations</p>'+table(['Tick','Observed channel = value'],a.a.map((r,k)=>[a.t+k,r.map((c,m)=>(c+1)+' = '+F(a.x[k][m])).join(', ')]))+(j==1?'<p>First always chooses offer 1.</p>':signals([['Predicted values',a.f[j]],['Future values',a.y]])+'<p>Bars scale separately.</p>')+table(['Future channel','Prediction','Actual'],a.y.map((v,k)=>[a.q[k]+1,j==1?'—':F(a.f[j][k]),F(v)]))+table(['Offer','Add channels','Subtract channels','Expected','Actual','Choice'],a.w.map((w,k)=>[k+1,...[1,-1].map(s=>a.q.filter((_,m)=>s*w[m]>0).map(t=>t+1).join(', ')),j==1?'—':F(pay(w,a.f[j])),F(pay(w,a.y)),a.pick[j]==k?'Chosen':'']))
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
