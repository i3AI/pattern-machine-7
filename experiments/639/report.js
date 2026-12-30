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
function tile(v,title,lost=[]){
return '<div style="display:inline-block;margin:6px;text-align:center"><svg role="img" aria-label="'+title+'" width="142" height="142" viewBox="0 0 14 14" style="background:#122637">'+v.flat().map((x,i)=>'<rect x="'+i%14+'" y="'+Math.floor(i/14)+'" width="1" height="1" fill="'+(lost.includes(i)?'#f4a942':'white')+'" opacity="'+Math.max(0,Math.min(1,x))+'"/>').join('')+'</svg><br>'+title+'</div>'}

const names=['References','Random','Global','Told','Self','Retrospective','Dense']
let periods=['128 · first','128 · second','128 · third','512 · first','512 · second','512 · third']
options('scene',periods);options('sample',['First','Largest excess vs Retrospective']);options('region',periods)
$('scene').value='4';$('region').value='4'
function dots(group,marked,h){
return '<svg role="img" aria-label="Measured groups and selected sites" viewBox="0 0 640 '+(20*Math.ceil(group.length/32))+'" width="100%" style="max-width:640px">'+group.map((v,j)=>'<circle cx="'+(10+20*(j%32))+'" cy="'+(10+20*Math.floor(j/32))+'" r="7" fill="'+['#269275','#e67722','#8261be','#13b6de','#c24b60','#938264','#3452ae','#969e1a'][v]+'" stroke="'+(j==h?'yellow':marked[j]?'#132442':'none')+'" stroke-width="3"><title>Site '+j+' · group '+v+'</title></circle>').join('')+'</svg>'
}
function draw(){
let r=R[n('seed')],w=r.worlds[Math.floor(n('scene')/3)],a=w.samples[2*(n('scene')%3)+n('sample')],h=a.h,i=n('region')
$('io').innerHTML='<p>Tick '+a.t+', command '+a.c+'. The selected site '+h+' (yellow) has the largest difference in squared error against Retrospective. Colors are true groups. Dark rings mark sites connected at read time to '+(a.ok[h]?'reference '+w.refs[a.idx[h]]:'the strongest candidate, below threshold')+'.</p>'+dots(w.group,a.links,h)+table(['Encounter','Four local values','Correct output'],[...a.history,[a.x,a.y]].map(([x,y],k)=>[k+1,V(x[h]),F(y[h])]))+table(['Model','Actual forecast','Squared error'],a.pred.map((v,k)=>[names[k],F(v[h]),F((v[h]-a.y[h])**2)]))+'<details><summary>All current measurements and forecasts</summary>'+table(['Site','Input','Answer',...names.slice(0,a.pred.length)],a.x.map((x,k)=>[k,V(x),F(a.y[k]),...a.pred.map(v=>F(v[k]))]))+'</details>'
let ns=names.slice(0,i<3?7:6),values=R.map(x=>x.cost[i].slice(0,ns.length))
$('scores').innerHTML=compare(avg(values),DATA.stats[i],ns)+table(['World','Coverage','Purity',...ns],values.map((a,k)=>[k,...R[k].diag[i].map(F),...a.map(F)]))
}
for(let id of ['scene','seed','sample','region'])$(id).onchange=draw
draw()
