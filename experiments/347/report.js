const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Dynamic','Static','Shared','Sensor','Known','Reversed'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('field',['Positive','Negative']);options('lag',[1,16]);options('sample',['First','Largest Dynamic error across delays'])
function draw(){
 const r=R[+$('item').value],j=+$('field').value,h=+$('lag').value,e=r.examples.filter(a=>a.domain===j)[+$('sample').value]
 $('demo').textContent='Tick '+(e.t+1)+'. Learned state ['+vec(e.high)+']. Target ['+vec(e.truth[h])+'].'
 $('pairs').innerHTML=table(['Model','Forecast','Meter','Squared distance'],K.map((k,i)=>[k,vec(e.pred[i][h]),vec(e.truth[h]),F(e.loss[i][h])]))
 $('inputs').innerHTML=table(['Input','Values'],[['Dynamic',vec(e.dynamic)],['Static',vec(e.static)],...e.history.map((a,i)=>['Tick '+(e.t-62+i),vec(a)])])
 $('stats').innerHTML=table(['Model','Practice','First return','Later'],K.map((k,i)=>[k,...[0,1,2].map(t=>{const v=R.reduce((s,a)=>s+a.error[t][j][i][h],0)/R.length;return F(v)+(t===1?'<div style="height:7px;background:#11867e;width:'+45*v+'px"></div>':'')})]))
}
for(const id of ['item','sample','field','lag'])$(id).onchange=draw
draw()
