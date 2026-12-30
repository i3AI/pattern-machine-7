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


const names=['Feedback','Plain','Half','Local','Product','Stale','Self','Only','Zero'],arrays=['Live','Silent'],hs=['Current','+1','+8']
options('scene',arrays.flatMap(x=>[x+' · ordinary tick',x+' · switch tick']));options('sample',['First','Largest loss vs Plain']);options('region',arrays.flatMap(a=>hs.flatMap(h=>['Follower','Independent','Leader','First eight','Other ticks'].map(x=>a+' '+h+' · '+x))));options('lag',hs)
options('point',['Follower site',...Array.from({length:256},(_,j)=>'Site '+j)]);options('ref',Array.from({length:32},(_,j)=>'Reference '+j))
$('scene').value='1'
function draw(){
let r=R[n('seed')],s=n('scene'),a=r.samples[2*s+n('sample')],i=n('region'),h=n('lag'),j=n('point')?n('point')-1:a.site,b=n('ref')
let path=r.trace.map((v,k)=>(k?'L':'M')+k+' '+(200-195*v[b])).join(' ')
$('io').innerHTML='<p>Measured warning weight at reference '+b+', group '+r.refgroup[b]+'. Top is full weight, bottom is zero. Ticks 3584–5631.</p><svg role="img" aria-label="Feedback weight" viewBox="0 0 2048 204" width="100%" style="background:#edf4f3"><path d="'+path+'" stroke="#126a70" fill="none" stroke-width="5"/></svg><p>Tick '+a.t+'. Weight '+F(a.w[0][b])+'. Group 1 follows group 0. Groups 2 and 3 change independently.</p>'+signals([['Local expectation',a.p[1][b]],['Warning from 32 ticks ago applied to recent state',a.p[7][b]],['Combined prior',a.p[0][b]]])+table(['Visible site','Inputs','Reading'],a.I.map((v,k)=>[v,V(a.x[k]),F(a.y[k])]))+'<p>Site '+j+' · query '+V(a.q[h][j])+' · measured answer '+F(a.target[h][j])+'.</p>'+table(['Method','Forecast','Squared error'],names.map((v,k)=>[v,F(a.pred[h][k][j]),F((a.pred[h][k][j]-a.target[h][j])**2)]))
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['World',...names],values.map((a,k)=>[k,...a.map(F)]))
}
for(let id of ['scene','seed','sample','region','point','lag','ref'])$(id).onchange=draw
draw()
