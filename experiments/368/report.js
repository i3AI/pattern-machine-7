const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Early','Alternatives','Compress','Random','Raw','Conditional'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', '),avg=f=>R.reduce((s,r)=>s+f(r),0)/R.length
options('item',R.map(r=>r.seed));options('task',['Flight','Room','Panel']);options('sample',['First','Worst Conditional error','Largest Compress gain']);$('task').value='2'
function draw(){
 const j=+$('task').value,r=R[+$('item').value],e=r.examples[j][+$('sample').value],l=r.logs[j],idx=i=>i===5?l.chosen:i
 $('demo').textContent='Conditional chose '+K[l.chosen]+'. Current command ['+vec(e.action)+']. Correct answer ['+vec(e.truth)+']. Validation totals cover 32 examples.'
 $('pairs').innerHTML=table(['Model','Validation total','Forecast','Squared error','Numbers sent'],K.map((k,i)=>[k,F(l.validation[idx(i)]),vec(e.pred[i]),F(e.loss[i]),l.width[idx(i)]]))
 $('inputs').innerHTML=table(['Input','Values before any extra command'],[['First sensor',vec(e.x)],['Second sensor',vec(e.other)],...K.map((k,i)=>[k,vec(e.codes[idx(i)])])])
 const means=K.map((k,i)=>avg(a=>a.score[j][i])),max=Math.max(...means)
 $('stats').innerHTML=table(['Method','Average numbers sent','Mean error'],K.map((k,i)=>[k,F(avg(a=>a.logs[j].width[i===5?a.logs[j].chosen:i])),F(means[i])+'<div style="height:7px;background:#11867e;width:'+160*means[i]/max+'px"></div>']))
}
for(const id of ['item','sample','task'])$(id).onchange=draw
draw()
