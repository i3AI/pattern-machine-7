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


const names=['Memory','Recent','Cumulative','Timescales','Refit','Told','Zero'],array=['Live','Silent'],horizons=['Current','+1','+8']
options('scene',array.flatMap(a=>['Outside switch window','First new','Repeated new','Original returns'].map(p=>a+' · '+p)))
options('sample',['First','Largest +8 loss vs Timescales']);options('region',array.flatMap(a=>horizons.flatMap(h=>['Changing','Unchanged','First new','Repeated new','Original returns'].map(x=>a+' '+h+' · '+x))))
options('lag',horizons);options('point',['Selected',...Array.from({length:256},(_,j)=>'Site '+j)]);options('ref',Array.from({length:32},(_,j)=>'Reference '+j))
$('scene').value='2';$('region').value='10';$('lag').value='2'
function draw(){
let r=R[n('seed')],s=n('scene'),a=r.samples[2*s+n('sample')],i=n('region'),h=n('lag'),j=n('point')?n('point')-1:a.site,b=n('ref')
let strip=(l,v)=>'<b>'+l+'</b><br><svg width="100%" viewBox="0 0 2560 70" preserveAspectRatio="none" height="30">'+v.map((x,k)=>'<rect x="'+k+'" y="0" width="1.2" height="70" fill="'+['#ccc','#198676','#b35030','#4189bd','#9252aa','#cab527','#393636'][x+1]+'"><title>Tick '+(k+1536)+' · '+x+'</title></rect>').join('')+'</svg>'
$('chart').innerHTML=strip('True rule',r.law.slice(1536,4096).map(v=>v[r.group[b]]))+strip('Selected memory',r.slots.slice(1536).map(v=>v[b]))+'<p>Ticks 1536–4095. Gray means no memory selected. Colors identify alternatives within each row. Compare change times, not color names.</p>'
$('io').innerHTML='<p>Tick '+a.t+'. Active array '+['A','B'][a.live]+'. Forecast for '+['A','B'][s<4?a.live:1-a.live]+'.</p>'+table(['Visible site','Input','Reading'],a.I.map((v,k)=>[v,V(a.x[k]),F(a.y[k])]))+signals([['Live reference '+b+' · four forecast values',a.st[h].slice(4*b,4*b+4)]])+'<p>Site '+j+' · query '+V(a.q[h][j])+' · true reading '+F(a.target[h][j])+'.</p>'+table(['Method','Forecast','Squared error'],names.map((v,k)=>[v,F(a.pred[h][k][j]),F((a.pred[h][k][j]-a.target[h][j])**2)]))
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['World',...names,'Peak live error'],values.map((a,k)=>[k,...a.map(F),F(R[k].peak)]))
}
for(let id of ['scene','seed','sample','region','point','lag','ref'])$(id).onchange=draw
draw()
