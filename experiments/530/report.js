const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
function picture(label,values){
let d=values.length;let cells=Array.from({length:784},(_,i)=>values[Math.floor(Math.floor(i/28)*d/28)][Math.floor(i%28*d/28)]).map((v,i)=>{let n=Math.round(255*v);return n?'<rect x="'+(i%28)+'" y="'+Math.floor(i/28)+'" width="1" height="1" fill="rgb('+n+','+n+','+n+')"/>':''}).join('')
return '<figure style="margin:6px;width:142px"><svg style="width:140px;background:#000" viewBox="0 0 28 28" shape-rendering="crispEdges" role="img" aria-label="'+label+'">'+cells+'</svg><figcaption>'+label+'</figcaption></figure>'
}
const phases=['All','Initial pairs','Unfamiliar pairs','One digit','Familiar return','After initial pairs']
options('phase',phases);$('phase').value='5'
options('seed',DATA.rows.map(r=>'World '+r.seed))
options('sample',['Initial','New pair','Solo','Return','Largest excess error on new pairs']);$('sample').value='1'

const K=['Local','Global','Shift','Dark','Half','Roll']
options('method',['Local','Global','Half']);$('method').value='2'
function draw(){
const e=DATA.rows[$('seed').value].samples[$('sample').value],p=+$('phase').value,i=+$('method').value,s=DATA.stats,max=Math.max(...s.cost[p])
$('io').innerHTML='<p>Frame '+e.t+' predicting frame '+(e.t+7)+'</p><div style="display:flex;flex-wrap:wrap">'+picture('Previous',e.prev)+picture('Current',e.x)+picture('Upper forecast',e.u)+picture('Actual future',e.target)+'</div><div style="display:flex;flex-wrap:wrap">'+K.map((k,j)=>picture(k+' '+F(e.cost[j]),e.out[j])).join('')+'</div><details><summary>Learned fractions for this image</summary><div style="display:flex;flex-wrap:wrap">'+e.w.map((a,j)=>picture(K[j],a)).join('')+'</div></details>'
$('stats').innerHTML=table(['Method','MSE','Saved %','95% interval','Wins /12','Worst %','World'],K.map((k,j)=>{let [m,l,h,n,w,u]=s.effects[p][i][j],v=s.cost[p][j];return [k,'<meter max="'+max+'" value="'+v+'"></meter> '+F(v),...(j==[0,1,4][i]?['selected','—','—','—','—']:[F(m),F(l)+' to '+F(h),n,F(w),u])]}))
}
for(let id of ['seed','sample','phase','method'])$(id).onchange=draw
draw()
