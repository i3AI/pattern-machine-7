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

const K=['Learned','Local','Common','Shuffle','Given']
options('sample',['Two pairs reversed','Unchanged','Highest regret on changes'])
options('load',['Two','Six']);options('button',Array.from({length:8},(_,i)=>'Button '+(i+1)));options('phase',['Two pairs reverse','No changes','At least one split','No split'])
function draw(){
let d=+$('load').value,r=DATA.rows[12*d+(+$('seed').value)],e=r.examples[$('sample').value],v=r.cases[e.j][e.i],b=+$('button').value,p=4*d+(+$('phase').value),tried=r.probes[e.i],left=[0,1,2,3,4,5,6,7].filter(u=>!tried.includes(u)),s=DATA.stats
const name=u=>(u<4?'+':'−')+(left[u%4]+1)
$('io').innerHTML=gallery([picture('Reference',e.reference),picture('Last display',e.display),picture('Estimated pattern',signed(e.estimate)),picture('True pattern',signed(e.state)),picture('Request',signed(e.q,24))])+table(['Tried','Response','Actually reversed'],tried.map((u,j)=>[u+1,F(v.values[j]),e.mask[u]<0?'Yes':'No']))+table(['Method','Press','Predicted contrast','Actual contrast','Regret'],K.map((k,i)=>[k,name(v.chosen[i]),F(v.pred[i][v.chosen[i]]),F(v.actual[v.chosen[i]]),F(v.loss[i])]))+table(['All options','Actual contrast','Squared loss'],v.actual.map((a,i)=>[name(i),F(a),F((a-.04)**2)]))
$('links').innerHTML='<h3>Learned links</h3>'+gallery([picture('Button '+(b+1),signed(r.T[b],4)),picture('Inferred partner '+(r.partner[b]+1),signed(r.T[r.partner[b]],4)),picture('True partner '+(r.truth[b]+1),signed(r.T[r.truth[b]],4))])+table(['Button','Inferred partner','Correlation','True partner'],r.partner.map((u,i)=>[i+1,u+1,F(r.corr[i][u]),r.truth[i]+1]))
let list=DATA.rows.slice(12*d,12*d+12).filter(x=>x.cost[p%4]!==null)
$('stats').innerHTML=stats({cost:[s.cost[p]],effects:[s.effects[p].map(v=>[...v.slice(0,5),list[v[5]].seed])]},0,K).replace('Wins /12','Wins /'+list.length)
}
for(let id of ['seed','sample','load','phase','button'])$(id).onchange=draw
draw()
