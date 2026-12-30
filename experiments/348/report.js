const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Prior','Gauge','History','Conflict','Blend','Direct'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', '),sum=a=>a.reduce((s,v)=>s+v,0)
options('item',R.map(r=>r.seed));options('stage',['Early','Middle','Stable']);options('quality',['Low','High']);options('sample',['First','Worst Conflict error','Largest gain over History']);$('quality').value='1'
function draw(){
 const j=+$('stage').value,h=+$('quality').value,e=R[+$('item').value].examples[6*j+3*h+(+$('sample').value)]
 $('demo').textContent='Tick '+(e.t+1)+', '+e.age+' ticks since change. Gauge noise '+e.sd+'. Meter ['+vec(e.truth)+'].'
 $('pairs').innerHTML=table(['Model','Estimate','Meter','Prior weight','Squared distance'],K.map((k,i)=>[k,vec(e.pred[i]),vec(e.truth),i>1&&i<5?F(e.weight[i-2]):'—',F(e.loss[i])]))
 $('inputs').innerHTML=table(['Input','Values'],[['Upper state',vec(e.state)],...e.history.map((a,i)=>['Tick '+(e.t-63+i),vec(a)])])
 const n=sum(R.map(r=>sum(r.counts[j][h])))
 const avg=(name,i)=>sum(R.map(r=>sum(r[name][j][h].map(a=>a[i]))))/n
 $('caption').textContent='Measured across '+n+' ticks at the selected noise level and time since change. Shorter bars mean lower squared distance.'
 $('stats').innerHTML=table(['Model','Mean error','Mean prior weight'],K.map((k,i)=>{const a=avg('errorSum',i);return [k,F(a)+'<div style="height:7px;background:#11867e;width:'+75*a+'px"></div>',i>1&&i<5?F(avg('weightSum',i-2)):'—']}))
}
for(const id of ['item','sample','stage','quality'])$(id).onchange=draw
draw()
