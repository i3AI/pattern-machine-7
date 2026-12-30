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
const names=["Value","Oldest","Random","Fixed","Unlimited","Before"],phases=["Handwriting return · regret","Handwriting return · prediction error","Paired action return · regret","Paired action return · prediction error","Handwriting · first 64 · regret","Handwriting · first 64 · prediction error","Paired actions · first 64 · regret","Paired actions · first 64 · prediction error","New tasks · late · regret","New tasks · late · prediction error"]
options('scene',phases);options('sample',['First trial','Worst for Value']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j],pair=Array.isArray(a.t),nums=b=>pair?b:b.map(q=>q[0]),first=nums(p),truth=nums(a.truth),best=first.indexOf(Math.max(...first)),show=b=>pair?F(b):V(b)
$('io').innerHTML='<p>Trial '+(a.i+1)+' · '+names[j]+' · '+(pair?'paired streams '+a.t.map(z=>z+1).join(' and '):'target stream '+(a.t+1))+'. Bars use separate scales.</p>'+signals([['Forecast for decision',first],['Actual value',truth]])+table(['Inputs','Forecast','Actual','Choice'],a.q.map((q,l)=>[pair?q.map(V).join(' / '):V(q),show(p[l]),show(a.truth[l]),l===best?'Chosen':'']))+'<details><summary>Evidence used to predict</summary><p>Inspected stream '+(a.s+1)+'</p>'+table(['Input','Response'],a.inspection[0].map((u,l)=>[V(u),V(a.inspection[1][l])]))+table(['Stream','Input','Response'],a.x.flatMap((row,h)=>row.map((u,l)=>[h+1,V(u),V(a.y[h][l]) ])))+'</details>'+table(['Policy','Original models remaining'],R[n('seed')].survive.map((c,l)=>[names[l],c]))
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
