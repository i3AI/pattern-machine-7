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
const names=['Repeat','Fixed','Flat','Pool','Recent','Named']
options('scene',["Initial B and C · 16 trials","Initial B and C · 128 trials","Returning B and C · 16 trials","Returning B and C · 128 trials","Familiar A · 16 trials","Familiar A · 128 trials"]);options('sample',['First','Worst Repeat regret']);options('lag',names);options('region',["Initial B and C · 16 trials · regret","Initial B and C · 16 trials · squared error","Initial B and C · 128 trials · regret","Initial B and C · 128 trials · squared error","Returning B and C · 16 trials · regret","Returning B and C · 16 trials · squared error","Returning B and C · 128 trials · regret","Returning B and C · 128 trials · squared error","Familiar A · 16 trials · regret","Familiar A · 16 trials · squared error","Familiar A · 128 trials · regret","Familiar A · 128 trials · squared error"])
function draw(){
let r=R[n('seed')],a=r.data[n('scene')][n('sample')],i=n('region'),j=n('lag')
$('io').innerHTML='<p>Control '+(a.i+1)+', trial '+(a.j+1)+'. The three weights show reliance on direct learning, familiar controls and accumulated controls. Bars are scaled separately.</p>'+table(['Method','Forecast','Decision','Regret'],[...names.map((m,k)=>[m,F(a.pred[k]),a.pred[k]>0?'Engage':'Skip',F((a.pred[k]>0)==(a.true>0)?0:Math.abs(a.true))]),['Truth',F(a.true),a.true>0?'Engage':'Skip','0']])+signals([['Weights for '+names[j],a.w[j]],['Prediction and truth',[a.pred[j],a.true]],...a.x.map((x,k)=>['Panel '+(k+1),x]),['Centered inputs',a.z]])+'<details><summary>Observed effects</summary>'+V(a.y)+'</details>'
let v=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
