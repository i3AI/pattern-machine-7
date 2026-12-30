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

const K=['Cancel','Raw','Reverse','Exact','Clean','Fresh']
options('phase',['Active digits','Active waves','Frozen digits','Frozen waves','Opening digits','Opening waves']);$('phase').value='1'
function draw(){
let r=DATA.rows[$('seed').value],p=+$('phase').value
let labels=['4 sources','4 sources','12 sources','12 sources'].map((v,i)=>((i+r.seed)%2?'Waves':'Digits')+' · '+v)
let slot=+$('sample').value;options('sample',labels);$('sample').value=''+slot
let e=r.samples[slot],held=p===2||p===3
$('io').innerHTML='<p>'+(held?'Visual memory frozen':'Frame '+e.t+' · signed button '+e.action+' · delay '+(e.t%4))+'</p>'+gallery(held?[picture('Future',e.future)]:[picture('Predicted effect',e.effect.map(row=>row.map(v=>Math.max(0,Math.min(1,.5+3*v))))),picture('Target',e.target)])+table(['Method','Previous','Input','Prediction','MSE'],K.map((k,i)=>[k,...(held?e.pair:e.inputs[i]).map(x=>picture('Observed',x)),picture('Next',(held?e.test:e.out)[i]),F((held?e.error:e.cost)[i])]))
$('stats').innerHTML=chart(p,'Cancel')
}
options('sample',['First','Second','Third','Fourth'])
for(let id of ['seed','phase','sample'])$(id).onchange=draw
draw()
