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
const names=['Bridge','Total','Self','Order','Known','First'],sizes=[16,64],labels=['First skill before','Joint early','First skill later','Joint later']
options('scene',sizes.map(v=>'Actions per interval '+v));options('sample',['Early joint','Later joint','Worst late Bridge decision']);options('lag',Array.from({length:8},(_,i)=>i+1));options('region',sizes.flatMap(v=>labels.map(s=>v+' · '+s)))
function draw(){
let r=R[n('seed')],l=n('scene'),a=r.data[l][n('sample')],i=n('region'),j=n('lag')
$('io').innerHTML='<p>Tick '+a.t+'. True display index '+a.true+'. Goal weights '+V(a.g)+'.</p>'+signals([['Action '+(j+1)+' inputs',a.x[j]]])+table(['Method','Forecast for this action','Chosen action','Regret','Matched display'],[...names.map((s,k)=>[s,V(a.p[k][j]),1+a.pick[k],F(a.loss[k]),a.matched[k]<0?'–':a.matched[k]]),['Truth',V(a.y[j]),'–','–','–']])+'<p>Choices apply to the whole menu.</p>'+table(['Action','Effects','Value'],a.y.map((z,t)=>[1+t,V(z),F(z.reduce((s,x,h)=>s+x*a.g[h],0))]))
let v=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))+table(['World','Bridge match %','Self %','Order %','Known %'],R.map((u,k)=>[k,...[0,2,3,4].map(j=>F(100*u.acc[Math.floor(i/4)][j]))]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
