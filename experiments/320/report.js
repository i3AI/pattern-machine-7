const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Behavior','Slot','Hold','Shift','Flat','Marked'],F=x=>x.toFixed(4)
options('item',R.map(r=>r.seed));options('block',R[0].examples.map(e=>e.block));options('site',Array.from({length:96},(_,i)=>i+1))
function draw(){
 const a=R[+$('item').value],e=a.examples[+$('block').value],j=+$('site').value
 $('demo').textContent='Rule at this site was '+['copy left','copy right','keep','negate','negative left','negative right'][e.rule[j]]+'. At this point '+e.slots+' slots were occupied. This run had '+a.merges+' merges in total.'
 const rows=[['Previous boundary',e.past],['Current input',e.x],['Behavior at +4',e.pred[0]],['Actual at +4',e.target]]
 $('chart').innerHTML='<p>Green means positive, orange negative. The outlined site is selected. The ends touch.</p>'+rows.map(([k,x])=>'<p>'+k+' · '+F(x[j])+'</p><div style="display:flex">'+x.map((y,i)=>'<span style="height:23px;flex:1;background:rgba('+(y<0?'223,134,55':'54,165,157')+','+Math.min(1,Math.abs(y))+');outline:'+(i===j?'2px solid black':'none')+'" title="'+(i+1)+' '+F(y)+'"></span>').join('')+'</div>').join('')
 $('pairs').innerHTML=table(['Four ticks ahead','Forecast','Actual'],K.map((k,i)=>[k,F(e.pred[i][j]),F(e.target[j])]))
 $('steps').innerHTML='<p>The lower learner sees each new reading as it arrives. The slower learner issued all four predictions at the start.</p>'+table(['Step','Lower','Slower','Slow weight','Blend','Actual'],e.weight.map((w,i)=>[i+1,F(e.lower[i][j]),F(e.path[i][j]),(100*w).toFixed(1)+'%',F(e.blend[i][j]),F(e.actual[i][j])]))
 const avg=fn=>F(R.reduce((s,r)=>s+fn(r),0)/R.length)
 $('stats').innerHTML=table(['Method','Initial','Negative','Return','Mixed','After merge'],K.map((k,i)=>[k,...[0,1,2,3].map(t=>avg(r=>r.phase[t][i])),avg(r=>r.after[i])]))
}
for(const id of ['item','block','site'])$(id).onchange=draw
draw()
