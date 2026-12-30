const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Learned','Single','Raw','Trace','Known','Reverse'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', '),avg=f=>R.reduce((s,r)=>s+f(r),0)/R.length
options('item',R.map(r=>r.seed));options('stage',['Early','Middle','Stable']);options('sample',['First','Worst Learned error','Largest cost of reversal']);$('stage').value='2'
function draw(){
 const j=+$('stage').value,e=R[+$('item').value].examples[3*j+(+$('sample').value)]
 $('demo').textContent='Tick '+(e.t+1)+', '+e.age+' ticks since change. Primary state ['+vec(e.state)+']. Meter ['+vec(e.truth)+'].'
 $('pairs').innerHTML=table(['Model','Forecast','Meter','Squared distance'],K.map((k,i)=>[k,vec(e.pred[i]),vec(e.truth),F(e.loss[i])]))
 $('inputs').innerHTML=table(['Input','Values'],[...K.map((k,i)=>[k,vec(e.ctx[i])]),...e.history.map((a,i)=>['Tick '+(e.t-15+i),vec(a)])])
 $('stats').innerHTML=table(['Model','Selected period','All ticks','Rule identified'],K.map((k,i)=>{const a=avg(r=>r.score[j][i]);return [k,F(a)+'<div style="height:7px;background:#11867e;width:'+40*a+'px"></div>',F(avg(r=>r.total[i])),i===5?'—':(100*avg(r=>r.accuracy[j][i])).toFixed(1)+'%']}))
}
for(const id of ['item','sample','stage'])$(id).onchange=draw
draw()

