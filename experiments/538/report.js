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

options('seed',DATA.rows.map(r=>'World '+r.seed))
options('sample',['Visit one','Visit two','First return','Second return','Largest excess error on return']);$('sample').value='2'
const gallery=a=>'<div style="display:flex;flex-wrap:wrap">'+a.join('')+'</div>'
const actions=a=>a.map((v,j)=>v?(v>0?'+':'−')+(j+1):'').filter(Boolean).join(' ')
function combine(a,m){return m[0].map((row,i)=>row.map((v,j)=>a.reduce((s,w,b)=>s+w*m[b][i][j],0)))}
const tint=(x,g)=>x.map(row=>row.map(v=>Math.max(0,Math.min(1,.5+g*v))))
const add=(x,y)=>x.map((r,i)=>r.map((v,j)=>v+y[i][j]))
function details(e){
return gallery([picture('Current frame '+e.t,e.x),picture('Request',tint(e.goal,24)),picture('Future without press',e.actual)])+table(['Method','Press','Predicted change','True change','Actual future','Improvement'],e.choices.map((a,j)=>{let y=combine(a,e.maps[6]);return [K[j]||'Best',actions(a),picture('Predicted',tint(combine(a,e.maps[j]),3)),picture('Measured',tint(y,3)),picture('Result',add(e.actual,y)),F(e.scores[j])]}))
}
const K=['Bridge','Near','Old','Scramble','EarlyExact','CleanBridge','Best']
options('sample',['First request','Second batch','Highest Bridge regret'])
options('button',Array.from({length:8},(_,i)=>'Button '+(i+1)))
options('phase',['Delayed regret','Effect error','Visual error','Immediate regret'])
function draw(){
const k=+$('seed').value,r=DATA.rows[k],a=DATA.examples[k],e=r.samples[$('sample').value],b=+$('button').value,p=+$('phase').value,s=DATA.stats,v=r.visual
$('io').innerHTML=details({...e,t:960,x:a.current,goal:e.q,actual:a.future,maps:r.maps})
$('maps').innerHTML=gallery([...r.inputs,...a.trueMaps].map((v,i)=>picture(['Old early','Old late','New early','True old early','True old late','True new early','True new late'][i],tint(v[b],3))))+gallery(r.maps.map((v,j)=>picture(K[j],tint(v[b],3))))
$('vision').innerHTML=gallery([picture('Immediate goal',tint(a.goal,24)),picture('Learned effect',tint(combine(a.choices[0],r.inputs[2]),3)),picture('Actual effect',tint(combine(a.choices[0],a.trueMaps[2]),3))])+'<p>Chosen '+actions(a.choices[0])+' · improvement '+F(a.scores[0])+' · best '+actions(a.choices[1])+' · '+F(a.scores[1])+'</p><p>Frame '+v.t+' · largest excess error over Old after reconnection</p>'+table(['Visual input','Previous','Current','Forecast','Target','Error'],v.out.map((o,j)=>[['Bridge','Old','No late correction'][j],...v.x[j].map(x=>picture('Input',x)),picture('Next',o),picture('Actual',v.target),F(v.cost[j])]))
let labels=p<2?[...K.slice(0,6),'Passive']:p===2?['Bridge','Old','No late correction']:['New early map','Passive']
const R=x=>x.toFixed(7)
$('stats').innerHTML=table(['Model','Error or regret','Difference','95% interval','Wins','Worst','World'],labels.map((l,j)=>{let [m,lo,hi,n,w,u]=s.effects[p][j];return [l,R(s.cost[p][j]),...(j?[R(m),R(lo)+' to '+R(hi),n,R(w),u]:['reference','—','—','—','—'])]}))
}
for(let id of ['seed','sample','button','phase'])$(id).onchange=draw
draw()
