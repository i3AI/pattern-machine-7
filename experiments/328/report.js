const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Exchange','Fixed','Local','Random','Full'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('sample',['First','Largest Exchange loss after compression','Largest gain over Local with products']);options('mode',['All products','Two numbers'])
function draw(){
 const r=R[+$('item').value],m=+$('mode').value,e=r.examples[+$('sample').value]
 $('demo').textContent='Test tick '+(e.i+1)+'. Goal weights ['+vec(e.goal)+']. True effects for the positive button ['+e.truth.join(', ')+'], after '+r.lag.join(' and ')+' ticks.'
 $('pairs').innerHTML=table(['Method','Predicted effects','Button','Regret','Estimated delays'],e.outputs.map((o,i)=>{const p=o.pairs[m];return [K[i],vec(p[0]),p[1],F(p[2]),r.models[i].methods[m].delay.join(', ')]}))
 $('inputs').innerHTML=table(['Method','Region','Input','Message','Next prediction','Actual next','Joint code if compressed'],e.outputs.flatMap((o,i)=>[0,1].map(j=>[K[i],j+1,vec(e.x[j]),vec(o.msg[j]),vec(o.near[j]),vec(e.actual[j]),vec(o.upper)])))
 const avg=f=>R.reduce((s,r)=>s+f(r),0)/R.length
 $('stats').innerHTML=table(['Method','Regret','Average loss','Sensor error'],K.map((k,i)=>{const a=avg(r=>r.models[i].methods[m].regret);return [k,F(a),'<div style="width:150px"><div style="height:12px;background:#178078;width:'+100*a+'%"></div></div>',F(avg(r=>r.models[i].near))]}))
}
for(const id of ['item','sample','mode'])$(id).onchange=draw
draw()
