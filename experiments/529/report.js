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
const phases=['All','Initial pairs','Unfamiliar pairs','One digit','Familiar return','After initial pairs']
options('phase',phases);$('phase').value='5'
options('seed',DATA.rows.map(r=>'World '+r.seed))
options('sample',['Initial','New pair','Solo','Return','Largest excess error on new pairs']);$('sample').value='1'

const K=['Repeat','Direct','Short','Copy','Roll']
options('level',['One frame','Three frames','Seven frames']);$('level').value='2'
function draw(){
let r=DATA.rows[$('seed').value],e=r.samples[$('sample').value],i=+$('level').value,a=e.levels[i]
$('io').innerHTML='<p>Frame '+e.t+' · measured inputs, target and forecasts with squared error</p><div style="display:flex;flex-wrap:wrap">'+picture('Full input',e.levels[0].x)+picture('Previous Repeat input',a.prev)+picture('Repeat input',a.x)+picture('Correct future',a.target)+'</div><div style="display:flex;flex-wrap:wrap">'+K.map((k,j)=>picture(k+' '+F(e.cost[i][j]),a.out[j])).join('')+'</div>'
$('stats').innerHTML=chart(3*(+$('phase').value)+i,'Repeat')
}
for(let id of ['level','phase','seed','sample'])$(id).onchange=draw
draw()
