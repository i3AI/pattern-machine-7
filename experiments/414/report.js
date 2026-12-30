const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['PP','PF','FP','FF','Raw','Mean'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', '),L=['P','F','Mean']
options('item',R.map(r=>r.seed));options('task',['Primary dial','Other dial']);options('sample',['First','Second','Third','Fourth'])
function draw(){
 const r=R[$('item').value],j=+$('task').value,e=r.examples[$('sample').value],part=x=>x.slice(4*j,4*j+4).map(F)
 $('pairs').innerHTML=table(['Group '+e.t,'Now','+1','+4','+8'],[['Actual',...part(e.taskTruth)],...K.map((k,i)=>[k,...part(e.taskPred[i])])])
 $('local').innerHTML=table(['Sensor rule','Four sources','Four followers'],[e.localTruth,...e.localPred].map((x,i)=>[i?L[i-1]:'Actual',vec(x.slice(0,4)),vec(x.slice(4))]))
 $('ins').innerHTML=table(['Unit','Input','Prediction','Actual','F input','F prediction','F target'],[...e.lower,...e.upper].map((v,i)=>[i<8?'Sensor '+(1+i):'Upper with '+L[i-8],vec(v.x),vec(v.p),vec(v.y),vec(v.projection.input),vec(v.projection.sent),vec(v.projection.targets)]))
 $('raw').innerHTML=table(['Reader','Inputs'],[...K,...L].map((k,i)=>[k,vec([...e.taskInputs,...e.localInputs][i])]))
 const a=K.map((k,v)=>R.reduce((s,x)=>s+x.score[v][j],0)/R.length)
 $('stats').innerHTML=table(['Method','Selected run','Mean','Relative error'],K.map((k,v)=>[k,F(r.score[v][j]),F(a[v]),'<div style="height:10px;background:teal;width:'+100*a[v]/Math.max(...a)+'%"></div>']))
}
for(const id of ['item','sample','task'])$(id).onchange=draw
draw()
