const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Current','Future','Raw','Mean'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', ')
options('item',R.map(r=>r.seed));options('world',['Motion','Probes','Text']);options('task',['A','B','C']);options('sample',['First','Second','Third','Fourth'])
function draw(){
 const j=+$('world').value,t=j===2,q=+$('task').value,group=t?[R[0].text]:R.map(x=>x.rows[j]),r=group[t?0:+$('item').value],e=r.examples[$('sample').value],part=x=>v(t?x.slice(4*q,4*q+4):x)
 $('info').textContent='Origin '+e.t+' · '+(t?'One corpus shared by all pairs. '+(q===2?'Uppercase, lowercase, newline, other':'Letters, digits, whitespace, other'):'Seed '+r.seed+' · all current dials')
 $('pairs').innerHTML=table(['Method','Prediction','Actual'],K.map((k,i)=>[k,part(e.taskPred[i]),part(e.taskTruth)]))
 $('local').innerHTML=t?'':table(['Local values','Sources','Followers'],[e.localTruth,...e.localPred].map((x,i)=>[i?K[i-1]:'Actual',v(x.slice(0,4)),v(x.slice(4))]))
 const names=['Next','Block','Shuffled']
 $('choice').innerHTML=table(['Policy','Current error','Future error','Selected'],r.validation.map((a,i)=>[names[i],...a.map(x=>x.toFixed(6)),K[r.picks[i]]]))
 $('more').innerHTML=table(['Sensor','Policy and map','Input','Prediction','Target'],r.decisions.flatMap((bank,h)=>bank.flatMap((pair,k)=>pair.map((a,i)=>[h+1,names[k]+' '+K[i],v(a.x),v(a.p),v(a.y)]))))
 const units=t?[e.unit]:e.units
 $('ins').innerHTML=table(['Unit','Input','Forecast','Actual','Eight-step input','Future prediction','Observed coordinates'],units.map((x,i)=>[i+1,v(t?e.local.x:e.x[i]),v(t?e.local.p:e.pred[i]),v(t?e.local.y:e.y[i]),v(x.input),v(x.pred),v(x.target)]))+table(['Method','Standardized inputs'],[...e.taskInputs,...(t?[]:e.localInputs)].map((x,i)=>[(i>=4?'Local ':'')+K[i%4],v(x)]))
 const a=K.map((k,i)=>group.reduce((s,x)=>s+(t?x.score[i][q]:x.score[i].slice(1).reduce((u,w)=>u+w,0)/(j+1)),0)/group.length)
 $('stats').innerHTML=table(['Method','Mean','Relative error'],K.map((k,i)=>[k,F(a[i]),'<div style="height:10px;background:teal;width:'+100*a[i]/Math.max(...a)+'%"></div>']))
}
for(const id of ['item','sample','task','world'])$(id).onchange=draw
draw()
