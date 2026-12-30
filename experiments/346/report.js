const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Dynamics','Raw','High','Static','Random','Known'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('field',['Motion','String']);options('lag',[1,16]);options('sample',['First','Largest Dynamics error across delays'])
function draw(){
 const r=R[+$('item').value],j=+$('field').value,h=+$('lag').value,e=r.examples.filter(a=>a.domain===j)[+$('sample').value]
 const choices=r.log[e.block-1][1]
 $('strip').innerHTML=table(['Method','Blocks used'],choices.map((a,i)=>[K[[0,3,4,5][i]],a.map(t=>'<span style="display:inline-block;text-align:center;width:26px;margin:1px;color:white;background:'+(r.log[t][0]?'#a64a15':'#185c94')+'">'+(t+1)+'</span>').join('')]))
 $('demo').textContent='Block '+e.block+', offset '+e.offset+'. Target ['+vec(e.truth[h])+'].'
 $('pairs').innerHTML=table(['Model','Forecast','Meter','Squared distance'],K.map((k,i)=>[k,vec(e.pred[i][h]),vec(e.truth[h]),F(e.loss[i][h])]))
 $('inputs').innerHTML=table(['Input','Values'],[['Dynamics upper state',vec(e.high)],...e.history.map((a,i)=>['Offset '+(e.offset+i-7),vec(a)]),...e.prefix.map((a,i)=>['Routing '+i,vec(a)])])
 $('stats').innerHTML=table(['Model','Practice','First return','Later'],K.map((k,i)=>[k,...[0,1,2].map(t=>F(R.reduce((s,a)=>s+a.error[t][j][i][h],0)/R.length))]))
}
for(const id of ['item','sample','field','lag'])$(id).onchange=draw
draw()
