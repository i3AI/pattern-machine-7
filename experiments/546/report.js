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

const names=['Transfer','Zero','Live','Local','Idle','Fixed'],domains=['Digits','Waves']
options('sample',['Start','Reversal','Late','Largest Transfer error'])
options('model',names);options('domain',domains);options('delay',['One frame','Three frames'])
options('phase',['First 16','Last 96 before reversal','First 16 after reversal','Last 96 after reversal','All decisions',...domains.flatMap(v=>[...['Online','Frozen after four','Frozen before control','Frozen after control'].flatMap(x=>[1,3].map(h=>v+' · '+x+' · +'+h)),v+' · next reference'])])
function draw(){
 let n=id=>+$(id).value,r=DATA.rows[n('seed')+12*n('load')],j=n('model'),e=r.examples[n('sample')],t=e.t,a=e.fields.map(v=>v[j]),p=n('phase')
 $('dec').innerHTML='<p>Decision '+t+' · '+names[j]+' chose '+action(r.acts[t][j])+'. Actual contrast '+F(r.hits[t][j])+' against goal 0.04. Gray means zero in signed images. White marks the requested brighter square.</p>'+gallery([picture('Request',signed(e.q,24)),picture('Reference',e.ref),picture('Previous estimate',signed(a[0])),picture('Predicted pattern',signed(a[1])),picture('Display',signed(a[2].map(row=>row.map(v=>v-.5)),1)),picture('Learning target',signed(a[2].map((row,i)=>row.map((v,l)=>v-e.ref[i][l])))),picture('True pattern',signed(a[3]))])+trace(r,j)
 let h=n('delay'),b=r.samples[n('domain')],c=r.scenes[n('domain')]
 $('movies').innerHTML='<p>Measured twelve-source movie at frame '+b.t+'.</p>'+gallery([picture('Previous',b.x[0]),picture('Current / Copy',b.x[1]),picture('Online',b.out[h]),picture('Roll',b.roll[h]),...b.frozen.map((v,i)=>picture(['After four','Before control','After control'][i],v[h])),picture('Target',b.target[h])])+'<p>Largest excess error over Copy during control, one frame ahead.</p>'+gallery([picture('Reference',c.x[0]),picture('Display / Copy',c.x[1]),picture('Forecast',c.out),picture('Target',c.target)])
 $('stats').innerHTML=stats(DATA.stats,p+23*n('load'),p<5?names:(p-5)%9===8?['Online','Copy']:['Shared rule','Roll','Copy'])
}
for(let id of ['load','seed','sample','model','domain','delay','phase'])$(id).onchange=draw
draw()
