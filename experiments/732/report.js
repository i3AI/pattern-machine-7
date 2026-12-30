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
const names=['Chain','Named','Pooled','Single','Wrong','Short','Given','First']
options('scene',['Body outcomes','Machine readings']);options('sample',['First choice','Worst Chain choice']);options('lag',Array.from({length:8},(_,i)=>i+1));options('region',['All decisions · regret','All decisions · error','Common start · regret','Common start · error'])
function draw(){
let r=R[n('seed')],a=r.data[n('sample')],i=n('region'),j=n('lag')
$('io').innerHTML='<p>Trial '+a.j+', decision '+(a.t+1)+'. Memory numbers for machine and body: '+r.roles.map(s=>s+1).join(', ')+'.</p>'+signals([['Machine settings · option '+(j+1),a.x[j]],['Goal weights',a.g]])+(n('scene')?signals([['True readings',a.motor[j]],...a.mid.map((p,k)=>[names[k],p[j]])]):table(['Method','Starting state','Forecast','Actual state for option','Choice','Regret'],names.map((s,k)=>[s,V(a.state[k]),V(a.p[k][j]),V(a.y[k][j]),a.pick[k]+1,F(a.loss[k])]))+table(['Option','Chain predicted value','Actual value from Chain state'],a.x.map((x,h)=>[h+1,...[a.p,a.y].map(v=>F(v[0][h].reduce((s,z,t)=>s+z*a.g[t],0)))])))
let v=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
