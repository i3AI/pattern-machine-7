const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Restore','Raw','High','Known','Recent','Pool'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('field',['Motion','String']);options('lag',[1,16]);options('sample',['First','Largest Restore error across delays'])
function draw(){
 const r=R[+$('item').value],j=+$('field').value,h=+$('lag').value,e=r.examples.filter(a=>a.domain===j)[+$('sample').value]
 $('strip').innerHTML=r.log.map(([d,k],i)=>'<span title="Block '+(i+1)+'" style="display:inline-block;text-align:center;width:22px;margin:1px;color:white;background:'+(d?'#a64a15':'#185c94')+'">'+(k+1)+'</span>').join('')
 $('demo').textContent='Block '+e.block+', offset '+e.offset+'. Memory '+(e.slot+1)+'. Target ['+vec(e.truth[h])+'].'
 $('pairs').innerHTML=table(['Model','Forecast','Meter','Squared distance'],K.map((k,i)=>[k,vec(e.pred[i][h]),vec(e.truth[h]),F(e.loss[i][h])]))
 $('inputs').innerHTML=table(['Input','Values'],[['Restore upper state',vec(e.high)],...e.history.map((a,i)=>['Offset '+(e.offset+i-7),vec(a)]),...e.prefix.map((a,i)=>['Routing '+i,vec(a)])])
 $('stats').innerHTML=table(['Model','Practice','First return','Later'],K.map((k,i)=>[k,...[0,1,2].map(t=>F(R.reduce((s,a)=>s+a.error[t][j][i][h],0)/R.length))]))
}
for(const id of ['item','sample','field','lag'])$(id).onchange=draw
draw()
