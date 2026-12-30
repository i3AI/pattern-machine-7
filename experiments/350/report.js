const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Cross','Local','Shift','Static','Trace','Known'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('condition',['Clean','Shared']);options('item',R.map(r=>r.seed));options('stage',['Early','Middle','Stable']);options('sample',['First','Worst Cross error','Largest gain over Local']);$('stage').value='2'
function draw(){
 const j=+$('stage').value,z=+$('condition').value,e=R[+$('item').value].conditions[z].examples[3*j+(+$('sample').value)],avg=f=>R.reduce((s,r)=>s+f(r.conditions[z]),0)/R.length
 $('demo').textContent='Tick '+(e.t+1)+', '+e.age+' ticks since change. Arrow ['+vec(e.state)+']. Meter ['+vec(e.truth)+'].'
 $('pairs').innerHTML=table(['Model','Forecast','Meter','Squared distance'],K.map((k,i)=>[k,vec(e.pred[i]),vec(e.truth),F(e.loss[i])]))
 $('inputs').innerHTML=table(['Model','Context','Rule score and two background predictions'],K.map((k,i)=>[k,vec(e.ctx[i]),vec(e.probe[i])]).concat([['Actual',vec(e.ctx[5]),vec(e.background)]]))+table(['Tick','A readings'],e.history.map((a,i)=>[e.t-14+i,vec(a)]))
 $('stats').innerHTML=table(['Model','Selected period','All ticks','Rule identified'],K.map((k,i)=>{const a=avg(r=>r.score[j][i]);return [k,F(a)+'<div style="height:7px;background:#11867e;width:'+90*a+'px"></div>',F(avg(r=>r.total[i])),(100*avg(r=>r.accuracy[j][i])).toFixed(1)+'%']}))
}
for(const id of ['item','sample','stage','condition'])$(id).onchange=draw
draw()
