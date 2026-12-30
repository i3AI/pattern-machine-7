const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
function picture(label,values){
let d=values.length;let cells=Array.from({length:784},(_,i)=>values[Math.floor(Math.floor(i/28)*d/28)][Math.floor(i%28*d/28)]).map((v,i)=>{let n=Math.round(255*v);return n?'<rect x="'+(i%28)+'" y="'+Math.floor(i/28)+'" width="1" height="1" fill="rgb('+n+','+n+','+n+')"/>':''}).join('')
return '<figure style="margin:6px;width:142px"><svg style="width:140px;background:#000" viewBox="0 0 28 28" shape-rendering="crispEdges" role="img" aria-label="'+label+'">'+cells+'</svg><figcaption>'+label+'</figcaption></figure>'
}
function chart(p,name){
const s=DATA.stats,max=Math.max(...s.cost[p])
return table(['Model','MSE','Saving','95% interval','Wins /12','Worst','World'],K.map((k,j)=>{let [m,l,h,n,w,u]=s.effects[p][j]||s.absolute[p][j],v=s.cost[p][j],unit=s.effects[p][j]?'%':' absolute';return [k,'<meter max="'+max+'" value="'+v+'"></meter> '+F(v),...(j?[F(m)+unit,F(l)+' to '+F(h),n,F(w),u]:['base','—','—','—','—'])]}))
}

options('seed',DATA.rows.slice(0,12).map(r=>'World '+r.seed))
options('sample',['Visit one','Visit two','First return','Second return','Largest excess error on return']);$('sample').value='2'
const gallery=a=>'<div style="display:flex;flex-wrap:wrap">'+a.join('')+'</div>'
const actions=a=>a.map((v,j)=>v?(v>0?'+':'−')+(j+1):'').filter(Boolean).join(' ')
function combine(a,m){return m[0].map((row,i)=>row.map((v,j)=>a.reduce((s,w,b)=>s+w*m[b][i][j],0)))}
const tint=(x,g)=>x.map(row=>row.map(v=>Math.max(0,Math.min(1,.5+g*v))))
const add=(x,y)=>x.map((r,i)=>r.map((v,j)=>v+y[i][j]))
function details(e){
return gallery([picture('Current frame '+e.t,e.x),picture('Request',tint(e.goal,24)),picture('Future without press',e.actual)])+table(['Method','Press','Predicted change','True change','Actual future','Improvement'],e.choices.map((a,j)=>{let y=combine(a,e.maps[5]);return [K[j]||'Best',actions(a),picture('Predicted',tint(combine(a,e.maps[j]),3)),picture('Measured',tint(y,3)),picture('Result',add(e.actual,y)),F(e.scores[j])]}))
}
function stats(s,p,labels){
const R=x=>x.toFixed(7),max=Math.max(...s.cost[p])
return table(['Method','Mean loss','Difference','95% interval','Wins /12','Worst','World'],labels.map((l,j)=>{let [m,lo,hi,n,w,u]=s.effects[p][j];return [l,'<meter max="'+max+'" value="'+s.cost[p][j]+'"></meter> '+R(s.cost[p][j]),...(j?[R(m),R(lo)+' to '+R(hi),n,R(w),u]:['reference','—','—','—','—'])]}))
}
options('load',['Two','Six'])
options('sample',['First','Second batch','Largest missed improvement'])
options('button',Array.from({length:8},(_,i)=>'Button '+(i+1)))
options('phase',['Late regret','Late effect error','Visual error','Role error'])
function vision(v,labels){
return '<p>Frame '+v.t+' · largest excess over no correction</p>'+table(['Method','Previous','Input','Forecast','Target','Error'],v.out.map((o,j)=>[labels[j],picture('Previous',v.prev),picture('Input',v.inputs[j]),picture('Next',o),picture('Actual',v.target),F(v.cost[j])]))
}
const K=['Discover','Shared','Random','Displaced','Given','Best']
options('practice',Array.from({length:16},(_,i)=>'Practice '+(i+1)))
function draw(){
let d=+$('load').value,r=DATA.rows[d*12+(+$('seed').value)],e=r.samples[$('sample').value],b=+$('button').value,i=+$('phase').value,t=+$('practice').value
$('io').innerHTML=details({...e,t:960,x:r.x,actual:r.actual,maps:r.maps})
$('maps').innerHTML=gallery([picture('New early',tint(r.query[b],3)),...r.mid.map((m,j)=>picture(K[j]+' middle',tint(m[b],3)))])+gallery(r.maps.map((m,j)=>picture(K[j]+' late',tint(m[b],3))))
$('vision').innerHTML=vision(r.visual,['Discover','Shared','No correction'])
const label=x=>x?'Early → middle':'Middle → late'
$('role').innerHTML=gallery(r.pair.map((m,j)=>picture(j?'Second effect':'First effect',tint(m[t],3))))+table(['First link error','Second link error','Assigned','Correct'],[[...r.dist[t].map(F),label(r.roles[0][t]),label(r.given[t])]])
$('stats').innerHTML=stats(DATA.stats,d*4+i,i<2?[...K.slice(0,5),'Passive']:i===2?['Discover','Shared','Passive']:['Discover','Random','Displaced','Chance'])
}
for(let id of ['seed','sample','button','phase','load','practice'])$(id).onchange=draw
draw()
