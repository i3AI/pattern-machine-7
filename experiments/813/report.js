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
const names=["Stored","Mean","Static","Copy","Direct","Privileged"],phases=["Overall · regret","Overall · error","Upper left · regret","Upper left · error","Upper right · regret","Upper right · error","Lower left · regret","Lower left · error","Lower right · regret","Lower right · error"]
function tile(im,t){
return '<svg width="210" viewBox="0 0 14 14" role="img" aria-label="Measured image with missing area outlined">'+im.flatMap((row,r)=>row.map((v,c)=>'<rect x="'+c+'" y="'+r+'" width="1" height="1" fill="rgb('+Array(3).fill(Math.round(255*(1-v))).join(',')+')"/>')).join('')+'<rect x="'+(3+4*Math.floor(t/2))+'" y="'+(3+7*(t%2))+'" width="4" height="4" fill="none" stroke="#eb5533" stroke-width=".15"/></svg>'
}
options('scene',phases);options('sample',['First window','Worst for Stored']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),s=a.source[j],p=a.pred[j],first=p.map(r=>r[0]),best=first.indexOf(Math.max(...first))
$('io').innerHTML='<p>Digit '+(1+a.i)+' · target '+(a.t+1)+' · '+names[j]+(s<0?' uses no other reading.':' inspects stream '+(s+1)+'.')+'</p>'+signals([['Predicted first values',first],['Actual first values',a.truth.map(r=>r[0])]])+table(['Input','Prediction','Actual','Choice'],a.q.map((q,l)=>[V(q),V(p[l]),V(a.truth[l]),l===best?'Chosen':'']))+(s<0?'':table(['Inspected input','Observed response'],a.a[s].map((x,l)=>[V(x),V(a.b[s][l])])))+'<p>Correct image with the target outlined in orange. The quadrant selector refers to the transposed view. The numeric input tables include a constant one.</p>'+tile(a.image,a.t)+'<details><summary>Image readings</summary>'+table(['Stream','Input','Observed response'],a.x.flatMap((p,b)=>p.map((x,l)=>[b+1,V(x),V(a.y[b][l])])))+'</details>'
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
