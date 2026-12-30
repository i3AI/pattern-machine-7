const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Target','Persistent','Scrambled','Private','Raw','Known'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed))
options('sample',['First','101','801','Worst Target on B','Worst Private on new A'])
options('task',['Original receiver','New A','New B'])
function draw(){
 const r=R[+$('item').value],e=r.examples[+$('sample').value],j=+$('task').value
 $('demo').textContent='Group '+e.t+' · Command '+F(e.cmd[j])+' · Correct response '+F(e.truth[j])
 $('chart').innerHTML=r.align.map((a,i)=>'<p>'+['Target','First local direction','Second local direction','Scrambled','Private message to first receiver'][i]+' · '+vec(a)+'</p><div style="background:#eee">'+a.map((v,k)=>'<div style="height:9px;width:'+100*v+'%;background:'+(k?'#b95818':'#14795c')+'"></div>').join('')+'</div>').join('')
 $('inputs').innerHTML=table(['Source command','Forecast','Reading'],e.inputs.map((x,i)=>[vec(x),F(e.forecast[i]),F(e.reading[i])]))+table(['Remote command','Initial prediction','Actual'],[[F(e.cmd[0]),F(e.remote),F(e.truth[0])]])
 $('pairs').innerHTML=table(['Model','Reader input before command','Prediction','Target','Squared error'],K.map((x,i)=>[x,vec(i===3&&j===0?e.sent:e.codes[i]),F(e.pred[i][j]),F(e.truth[j]),F(e.loss[i][j])]))
 $('stats').innerHTML=table(['Model','Original','New A','New B'],K.map((x,i)=>[x,...[0,1,2].map(j=>F(R.reduce((s,a)=>s+a.score[i][j],0)/R.length))]))
}
for(const id of ['item','sample','task'])$(id).onchange=draw
draw()
