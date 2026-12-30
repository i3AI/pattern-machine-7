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

const names=['Effect','Raw','Shuffled','Privileged','Blind','Visible','Idle'],readers=[...names.slice(0,3),...names.slice(0,3).map(x=>x+' prior')]
options('model',names);options('sample',['First','Late','Largest Effect error'])
options('phase',['Whole','First 16','Last 96'].flatMap(x=>['goal','hidden pixels','hidden contrast'].map(y=>x+' · '+y)))
function draw(){
 const n=id=>+$(id).value,r=DATA.rows[12*n('load')+n('seed')],j=n('model'),p=n('phase'),e=r.samples[n('sample')],t=e.t,a=r.acts[t][j]
 $('gallery').innerHTML='<p>Decision '+t+' · '+action(a)+' · '+(j===6?'No forecast':'Forecast '+F(e.scores[j][a]))+' · achieved '+F(r.hits[t][j])+' · goal 0.04. Gray means zero or hidden. Blind ignores visible evidence. Visible predicts only the grid.</p>'+gallery([picture('Request',signed(e.q,24)),...(j===6?[]:[picture('Forecast',signed(e.out[j]))]),picture('Visible evidence',signed(e.x[j])),picture('Actual pattern',signed(e.target[j]))])+trace(r,j)
 $('readers').innerHTML='<p>Same press and evidence for each reader on the Effect trajectory.</p>'+gallery([picture('Input',signed(e.x[0])),...readers.map((v,i)=>picture(v,signed(e.readers[i]))),picture('Target',signed(e.target[0]))])
 $('summary').innerHTML=stats(DATA.stats,9*n('load')+p,p%3===0?names:readers)
}
for(let id of ['seed','load','model','sample','phase'])$(id).onchange=draw
draw()
