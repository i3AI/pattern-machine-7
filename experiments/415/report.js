const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,T=R[0].text,K=['P','End','Random','Every','Raw','Mean'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',[...R.map(r=>'Probe '+r.seed),'Text']);options('task',['A','B','C (text only)']);options('sample',['First','Second','Third','Fourth']);options('mode',['End','Random','Every'])
function draw(){
 const i=+$('item').value,txt=i===R.length,q=+$('task').value,j=txt?q:Math.min(q,1),m=+$('mode').value,r=txt?T:R[i],e=r.examples[$('sample').value],part=x=>x.slice(4*j,4*j+4).map(F)
 const names=txt?K.slice(1):K,group=txt?[T]:R,labels=txt?(j===2?['Upper','Lower','Newline','Other']:['Letters','Digits','Whitespace','Other']):['Now','+1','+4','+8']
 $('plot').innerHTML=table(['Schedule','Training examples per unit'],r.counts.map((n,v)=>[K[v+1],n]))
 $('note').textContent=(!txt&&q===2?'C applies only to text. Showing B for probes. ':'')+'Origin '+e.t+' · '+K[m+1]+' selected for the internal examples. Counts are at the last map update.'
 $('pairs').innerHTML=table(['Method',...labels],[['Actual',...part(txt?e.target:e.taskTruth)],...names.map((k,v)=>[k,...part((txt?e.pred:e.taskPred)[v])])])
 const localNames=['P','End','Random','Every','Mean']
 $('local').innerHTML=txt?'':table(['Lower rule','Four sources','Four followers'],[e.localTruth,...e.localPred].map((x,v)=>[v?localNames[v-1]:'Actual',vec(x.slice(0,4)),vec(x.slice(4))]))
 const stages=txt?[[e.local,e.projections[m],'Byte']]:[...e.lower.map((x,v)=>[x,x.projections[m],'Sensor '+(v+1)]),...e.upper.map((x,v)=>[x,x.projection,'Upper with '+K[v]])]
 $('ins').innerHTML=table(['Stage','Input','Forecast','Actual','Projection input','Forecast','Target'],stages.map(([x,p,k])=>[k,vec(x.x),vec(x.p),vec(x.y),vec(p.input),vec(p.sent),vec(p.targets)]))
 $('raw').innerHTML=table(['Reader','Inputs'],(txt?e.inputs:[...e.taskInputs,...e.localInputs]).map((x,v)=>[v<names.length?names[v]:'Local '+localNames[v-names.length],vec(x)]))
 const a=names.map((k,v)=>group.reduce((s,x)=>s+x.score[v][j],0)/group.length)
 $('stats').innerHTML=table(['Method','Mean error','Mean gain retained','Relative error'],names.map((k,v)=>[k,F(a[v]),(100*group.reduce((s,x)=>s+x.gain[v][j],0)/group.length).toFixed(1)+'%','<div style="height:10px;background:teal;width:'+100*a[v]/Math.max(...a)+'%"></div>']))
}
for(const id of ['item','sample','task','mode'])$(id).onchange=draw
draw()
