const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['PP','PF','FP','FF','GP','GF','History','Mean'],L=['P','F','G','Mean'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', ')
options('item',R.map(r=>r.seed));options('task',['Current dial','Future dial','Velocity']);options('sample',['First','513th','Later','Last'])
function draw(){
 const r=R[$('item').value],e=r.examples[$('sample').value],j=+$('task').value
 $('pairs').innerHTML=table(['Transition '+e.t,'Current','32 ahead'],[e.taskTruth,...e.taskPred].map((x,i)=>[i?K[i-1]:'Actual',...x.map(F)]))
 $('local').innerHTML=table(['Velocity','Sources','Followers'],[e.localTruth,...e.localPred].map((x,i)=>[i?L[i-1]:'Actual',v(x.slice(0,4)),v(x.slice(4))]))
 $('ins').innerHTML=table(['Sensor','Previous','Prediction','Actual'],e.x.map((x,i)=>[i+1,v(x),v(e.pred[i]),v(e.y[i])]))+table(['Upper','Sources','Predicted','Observed'],e.messages.map((x,i)=>[L[i],v(x.slice(0,4)),v(e.upper[i]),v(x.slice(4))]))+table(['Reader','Standardized inputs'],[...e.taskInputs,...e.localInputs].map((x,i)=>[[...K,...L][i],v(x)]))
 const names=j===2?L:K,a=names.map((k,i)=>R.reduce((s,x)=>s+(j===2?x.localScore[i]:x.score[i][j]),0)/R.length)
 $('stats').innerHTML=table(['Method','Mean','Relative error'],names.map((k,i)=>[k,F(a[i]),'<div style="height:10px;background:teal;width:'+100*a[i]/Math.max(...a)+'%"></div>']))
}
for(const id of ['item','sample','task'])$(id).onchange=draw
draw()
