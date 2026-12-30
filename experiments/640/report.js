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
function dots(group,marked,h){
return '<svg role="img" aria-label="Measured groups and selected sites" viewBox="0 0 640 '+(20*Math.ceil(group.length/32))+'" width="100%" style="max-width:640px">'+group.map((v,j)=>'<circle cx="'+(10+20*(j%32))+'" cy="'+(10+20*Math.floor(j/32))+'" r="7" fill="'+['#269275','#e67722','#8261be','#13b6de','#c24b60','#938264','#3452ae','#969e1a'][v]+'" stroke="'+(j==h?'yellow':marked[j]?'#132442':'none')+'" stroke-width="3"><title>Site '+j+' · group '+v+'</title></circle>').join('')+'</svg>'
}

const names=['Fitted','Mean','Random','Self','Told','Persist','Zero','Law']
let periods=['Initial','Sign input','Return'],groups=[...periods,'Without reset','Across reset']
options('scene',periods);options('sample',['First','Largest eight-tick excess vs Persist']);options('region',[...groups.map(x=>x+' · +1'),...groups.map(x=>x+' · +8')]);options('lag',['+1','+8'])
options('point',['Highlighted',...Array.from({length:256},(_,j)=>'Site '+j)])
$('scene').value='1';$('region').value='6';$('lag').value='1'
function draw(){
let r=R[n('seed')],a=r.samples[2*n('scene')+n('sample')],i=n('region'),h=n('lag'),j=n('point')?n('point')-1:a.j,b=a.index[j]
$('io').innerHTML='<p>Tick '+a.t+'. Colors show true membership. Dark rings mark the observed sites used to estimate the highlighted site’s state. The yellow site had the largest excess squared error over Persist at +8 on this tick.</p>'+dots(r.group,a.links,a.j)+'<h3>Inspecting site '+j+'</h3><p>Current input '+V(a.x[j])+', output '+F(a.y[j])+'. Selected reference site '+(a.ok[j]?r.refs[b]:'none')+'. '+(a.changed[h][j]?'A reset occurred before the target.':'No reset intervened.')+'</p>'+signals([['Estimated state at reference',a.z[b]],['Forecast state at reference',a.upper[h][b]],['Future measurement vector supplied',a.q[h][j]]])+'<p>True future reading '+F(a.target[h][j])+'.</p>'+table(['Method','Forecast','Squared error'],a.pred[h].map((p,k)=>[names[k],F(p[j]),F((p[j]-a.target[h][j])**2)]))+'<details><summary>All current observations</summary>'+table(['Site','Inputs','Output'],a.x.map((x,k)=>[k,V(x),F(a.y[k])]))+'</details>'
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['World',...names],values.map((a,k)=>[k,...a.map(F)]))+(i%5<3?table(['World','Assigned fraction','Correct among assigned'],R.map((x,k)=>[k,...x.diag[i%5].map(F)])):'')
}
for(let id of ['scene','seed','sample','region','point','lag'])$(id).onchange=draw
draw()
