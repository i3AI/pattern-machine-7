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
const periods=['Digits · 1','Digits · 4','Digits · 12','Waves · 1','Waves · 4','Waves · 12','Digits · returns','Waves · returns','Digits · first scenes back','Waves · first scenes back']
options('phase',periods);$('phase').value='6'
options('sample',[...periods.slice(0,6),'Largest excess error on returns']);$('sample').value='2'
const K=['Joint','Flat','Shift','Half','Roll','Copy']
options('level',['One frame','Three frames','Seven frames']);$('level').value='1'
function draw(){
const e=DATA.rows[$('seed').value].samples[$('sample').value],i=+$('level').value,a=e.levels[i],h=[1,3,7][i]
$('io').innerHTML=gallery(e.x.map((v,j)=>picture('Frame '+(e.t-3+j),v)))
$('detail').innerHTML=gallery([picture('Broad at '+(e.t-(i?0:2)),a.upper),picture('Actual '+(e.t+h),a.target)])+gallery(a.out.map((v,j)=>picture(K[j]+' '+F(a.cost[j]),v)))+table(['Receiver','Copy weight','Broad weight'],a.weights.map((w,j)=>[K[j],F(w[0]),j===1?'—':F(w[1])]))
$('stats').innerHTML=chart(3*(+$('phase').value)+i,'Joint')
}
for(const id of ['seed','sample','phase','level'])$(id).onchange=draw
draw()
