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
const names=["Group","Pool","Shuffle","Recent","Similar","Named","Given","Fixed"]
options('scene',['New B and C','Familiar A']);options('sample',['First','Worst Group regret']);options('lag',names);options('region',['New regret','New squared error','Familiar regret','Familiar squared error'])
function grid(r){
return '<svg viewBox="0 0 360 60" width="360" role="img" aria-label="Groups colored by actual family">'+r.tag.map((g,k)=>[g,k]).sort((a,b)=>a[0]-b[0]).map(([g,k],i)=>'<rect x="'+5*i+'" y="'+g*8+'" width="4.5" height="7" fill="'+['#008576','#be5c2f','#5562b5'][r.ids[k]]+'"><title>Group '+(g+1)+' · family '+('ABC'[r.ids[k]])+'</title></rect>').join('')+'</svg>'
}
function draw(){
let r=R[n('seed')],a=r.data[n('scene')][n('sample')],i=n('region'),j=n('lag')
$('io').innerHTML='<h3>Discovered groups</h3><p>Each row is a learned group. Each mark is one archived control. Colors show actual families for evaluation. A is green, B orange and C blue. Same-family pairs within groups · '+(100*r.purity[0]).toFixed(1)+'%.</p>'+grid(r)+'<p>Control '+(a.i+1)+', trial '+(a.j+1)+'. Weights start with the direct and earlier machine forecasts, followed by each archive contribution. Bars use separate scales.</p>'+table(['Method','Forecast','Decision','Regret'],[...names.map((m,k)=>[m,F(a.pred[k]),a.pred[k]>0?'Engage':'Skip',F((a.pred[k]>0)==(a.true>0)?0:Math.abs(a.true))]),['Truth',F(a.true),a.true>0?'Engage':'Skip','0']])+signals([['Weights for '+names[j],a.w[j]],['Prediction and truth',[a.pred[j],a.true]],...a.x.map((x,k)=>['Panel '+(k+1),x]),['Centered inputs',a.z],['Learning outcomes',a.y]])
let v=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
