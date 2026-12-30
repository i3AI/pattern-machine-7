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
const names=['Infer','NoStore','Window','Error','Persist','Told']
const phases=["Later trials","Returns · trials 17–48","New relatives · trials 17–48","Returns · first 16"]
options('scene',phases);options('sample',['First','Worst Infer regret']);options('lag',names);options('region',phases.flatMap(s=>[s+' · regret',s+' · squared error']))
function ticks(r,j,a){
let m=Math.max(...r.starts,a.i,...r.cuts[j].map(x=>8*x))+176
return '<svg viewBox="0 0 660 68" width="100%" role="img" aria-label="Actual changes and model restarts">'+[r.starts.slice(1),r.cuts[j].map(x=>x*8)].map((z,k)=>z.map(x=>'<rect x="'+(650*x/m)+'" y="'+(k*32+4)+'" width="2" height="24" fill="'+(k?'#008576':'#7a808e')+'"/>').join('')).join('')+'<path d="M'+650*a.i/m+' 0v68" stroke="#c34a10" stroke-width="3"/></svg>'
}
function draw(){
let r=R[n('seed')],a=r.data[n('scene')][n('sample')],i=n('region'),j=n('lag')
$('io').innerHTML='<p>Trial '+(a.i+1)+', '+(a.age+1)+' in this visit. Real changes above, '+names[j]+' restarts below ('+r.cuts[j].length+'). The orange mark locates this trial.</p>'+ticks(r,j,a)+table(['Method','Effect','Decision','Regret','Memory weight'],[...names.map((m,k)=>[m,F(a.pred[k]),a.pred[k]>0?'Pull':'Skip',F((a.pred[k]>0)==(a.true>0)?0:Math.abs(a.true)),F(a.w[k])]),['Truth',F(a.true),a.true>0?'Pull':'Skip','0','—']])+signals([['Forecast, true effect, noisy reading',[a.pred[j],a.true,a.obs]],...a.x.map((v,k)=>['Panel '+(k+1),v]),['Centered forecasts',a.z]])
let v=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
