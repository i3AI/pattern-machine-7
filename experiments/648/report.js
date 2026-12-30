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


const names=['Higher','Persist','Raw','Product','Local','Displaced','CurrentTruth','FutureTruth']
options('scene',['Rule stays','Rule differs']);options('sample',['First','Worst vs Persist'])
options('region',['Follower','Independent','Leader','Follower changes','Follower stays'])
options('point',['First follower site',...Array.from({length:256},(_,j)=>'Site '+j)])
options('ref',Array.from({length:32},(_,j)=>'Reference '+j))
$('scene').value='1'
function draw(){
let r=R[n('seed')],a=r.samples[2*n('scene')+n('sample')],i=n('region'),j=n('point')?n('point')-1:r.group.indexOf(1),b=n('ref')
let strip=(label,arr)=>'<b>'+label+'</b><br><svg width="100%" viewBox="0 0 160 6" preserveAspectRatio="none" height="24">'+arr.map((v,k)=>'<rect x="'+k+'" width="1.1" height="6" fill="'+['#aaa','#168179','#a14923','#568ab9','#9368ae','#bb9e29','#46444c'][v+1]+'"><title>Tick '+(a.t+k-124)+' · '+v+'</title></rect>').join('')+'<path d="M124 0V6 M157 0V6" stroke="#111" stroke-width=".6"/></svg>'
$('io').innerHTML='<p>Measured history. Black marks show the query tick '+a.t+' and target tick '+(a.t+33)+'. The learner never sees the true rule labels. Gray marks future or unavailable memory selections.</p>'+strip('Leader rule',r.law.slice(a.t-124,a.t+36).map(x=>x[0]))+strip('Follower rule',r.law.slice(a.t-124,a.t+36).map(x=>x[1]))+strip('Selected slot at reference '+b+' (group '+r.refgroup[b]+')',Array.from({length:160},(_,k)=>k<=124?r.slots[a.t-124+k][b]:-1))+'<p>Group 0 leads and group 1 follows. Groups 2 and 3 are independent.</p>'+signals([['Estimated starting state at reference '+b,a.s[b]],['Current transformation',a.rules[1][b].flat()],['Predicted transformation 32 ticks later',a.rules[0][b].flat()]])+'<p>Silent site '+j+' · group '+r.group[j]+' · query '+V(a.q[j])+' · correct reading '+F(a.target[j])+'.</p>'+table(['Method','Forecast','Squared error'],names.map((v,k)=>[v,F(a.pred[k][j]),F((a.pred[k][j]-a.target[j])**2)]))+'<details><summary>Full starting preview and target queries</summary>'+table(['Site','Active inputs','Active reading','Silent inputs','Silent answer'],a.x.map((x,k)=>[k,V(x),F(a.y[k]),V(a.q[k]),F(a.target[k])]))+'</details>'
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['World',...names,'Switch queries'],values.map((a,k)=>[k,...a.map(F),R[k].count]))
}
for(let id of ['scene','seed','sample','region','point','ref'])$(id).onchange=draw
draw()
