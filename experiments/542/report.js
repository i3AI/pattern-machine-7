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
function trace(r,j){
const w=760,h=180,pts=r.hits.map((v,i)=>[i,v[j]])
const m=Math.max(.08,...pts.map(x=>Math.abs(x[1]))),Y=v=>90-82*v/m
return '<svg viewBox="0 0 760 180" role="img" aria-label="Achieved contrast over 384 decisions" style="width:100%;background:#f1f5f4"><path stroke="#a56b35" stroke-dasharray="5 4" d="M0 '+Y(.04)+'H760 M380 0V180"/><path stroke="#9aa" d="M0 90H760"/><polyline fill="none" stroke="#12685c" stroke-width="1.5" points="'+pts.map(([t,v])=>[t*759/383,Y(v)].join(',')).join(' ')+'"/></svg><p>Measured contrast from decision 0 to 383. The vertical line marks reversal, the dashed horizontal line the goal, and the solid line zero. Range ±'+m.toFixed(3)+'.</p>'
}
function signed(x,g=2){return x.map(a=>a.map(v=>Math.max(0,Math.min(1,.5+g*v))))}
function action(u){return u===16?'Idle':(u<8?'+':'−')+(1+u%8)}
function stats(s,p,labels){
const R=x=>x.toFixed(7),max=Math.max(...s.cost[p])
return table(['Method','Mean loss','Difference','95% interval','Wins /12','Worst','World'],labels.map((l,j)=>{let [m,lo,hi,n,w,u]=s.effects[p][j];return [l,'<meter max="'+max+'" value="'+s.cost[p][j]+'"></meter> '+R(s.cost[p][j]),...(j?[R(m),R(lo)+' to '+R(hi),n,R(w),u]:['reference','—','—','—','—'])]}))
}

options('load',['Two','Six'])
options('sample',['First decision','Before reversal','Reversal','Eight decisions later','Late recovery','Largest Live error'])
const periods=['First 16','Before · last 96','Reversal · first 16','After · last 96','Whole first half','Whole second half','Digit forecast','Wave forecast']
options('phase',periods)

const K=['Both','ToVision','ToControl','Neither']
options('method',K)
options('phase',['Control · all','First 16','Before · last 96','Reversal · first 16','After · last 96','Whole second half','Next reference · digits','Next reference · waves','Background forecast · digits','Background forecast · waves','Pattern estimate · digits','Pattern estimate · waves'])
function draw(){
let d=+$('load').value,r=DATA.rows[d*12+(+$('seed').value)],e=r.examples[$('sample').value],p=+$('phase').value,t=e.t
$('trace').innerHTML=trace(r,+$('method').value)
$('io').innerHTML=gallery([picture('Goal at '+t,signed(e.goal,24)),picture('Reference',e.ref),picture('Movie underneath',e.movie),picture('Next reference',e.target)])+table(['Method','Press','Predicted pattern','True pattern','Display','Estimated pattern','Contrast'],K.map((k,j)=>[k,action(r.acts[t][j]),picture('Prediction',signed(e.pred[j])),picture('Actual',signed(e.actual[j])),picture('Observed',e.display[j]),picture('Estimate',signed(e.est[j])),F(r.hits[t][j])]))+table(['Vision','Movie forecast','Input after press','Next forecast','Target'],[...K,'Clean'].map((k,j)=>[k,picture('Movie',j===4?e.clean[0]:e.prior[j]),picture('Input',j===4?e.movie:e.x[j]),picture('Forecast',j===4?e.clean[1]:e.out[j]),picture('Actual',e.target)]))
$('stats').innerHTML=stats(DATA.stats,12*d+p,p>=6&&p<=9?[...K,'Clean']:K)
}
for(let id of ['seed','sample','load','phase','method'])$(id).onchange=draw
draw()
