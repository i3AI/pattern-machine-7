const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Current','Future','Taught','Raw','Mean'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', ')
options('item',R.map(r=>r.seed));options('world',['Motion','Probes','Text']);options('task',['A','B','C']);options('sample',['First','Second','Third','Fourth'])
function draw(){
 const j=+$('world').value,t=j===2,q=+$('task').value,group=t?[R[0].text]:R.map(x=>x.rows[j]),r=group[t?0:+$('item').value],e=r.examples[$('sample').value],part=x=>v(t?x.slice(4*q,4*q+4):x)
 $('info').textContent='Origin '+e.t+' · '+(t?'One corpus shared by all pairs. '+(q===2?'Uppercase, lowercase, newline, other':'Letters, digits, whitespace, other'):'Seed '+r.seed+' · all current dials')
 $('pairs').innerHTML=table(['Method','Prediction','Actual'],K.map((k,i)=>[k,part(e.taskPred[i]),part(e.taskTruth)]))
 $('local').innerHTML=t?'':table(['Local values','Sources','Followers'],[e.localTruth,...e.localPred].map((x,i)=>[i?K[i-1]:'Actual',v(x.slice(0,4)),v(x.slice(4))]))
 $('choice').innerHTML=table(['First question','Validation error','Chosen'],r.decisions.map((a,i)=>[K[Math.floor(i/2)]+(i%2?' shuffled':''),F(a.error),r.picks[i%2]===Math.floor(i/2)?'Yes':'No']))
 $('more').innerHTML=table(['First question example','Inputs','Output','Target'],[...r.decisions,...r.teachers].map((a,i)=>[i<4?K[Math.floor(i/2)]+(i%2?' shuffled':''):'Taught '+(i-3),v(a.x),v(a.p),v(a.y)]))
 const units=t?[e.unit]:e.units
 $('ins').innerHTML=table(['Unit','Input','Forecast','Actual','Eight-step input','Future prediction','Observed coordinates'],units.map((x,i)=>[i+1,v(t?e.local.x:e.x[i]),v(t?e.local.p:e.pred[i]),v(t?e.local.y:e.y[i]),v(x.input),v(x.pred),v(x.target)]))+table(['Method','Standardized inputs'],[...e.taskInputs,...(t?[]:e.localInputs)].map((x,i)=>[(i>=5?'Local ':'')+K[i%5],v(x)]))
 const a=K.map((k,i)=>group.reduce((s,x)=>s+(t?x.score[i][q]:x.score[i].slice(1).reduce((u,w)=>u+w,0)/(j+1)),0)/group.length)
 $('stats').innerHTML=table(['Method','Mean','Relative error'],K.map((k,i)=>[k,F(a[i]),'<div style="height:10px;background:teal;width:'+100*a[i]/Math.max(...a)+'%"></div>']))
}
for(const id of ['item','sample','task','world'])$(id).onchange=draw
draw()
