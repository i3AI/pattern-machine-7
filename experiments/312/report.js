const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Loop','Stay','Uniform','Count','Wrong','Marked','Perfect'],F=x=>x.toFixed(3)
options('stream',['Structured','Independent']);options('item',R.map(r=>r.seed));options('sample',['First','Largest gap to Perfect','Largest gain over Uniform']);options('method',K)
function draw(){
 const A=R.map(r=>r[+$('stream').value?'independent':'structured']),e=A[+$('item').value].examples[+$('sample').value],m=+$('method').value
 $('demo').textContent='Tick '+e.tick+'. The next machine was '+('ABCD'[e.rule])+'. A plus or minus sign indicates the signal sent to that button.'
 $('pairs').innerHTML=table(['Method','Button','Score'],K.map((k,i)=>[k,(e.choice[i]<6?'+':'−')+(e.choice[i]%6+1),F(e.reward[i])]))
 $('details').innerHTML=table([K[m],1,2,3,4,5,6],[['Goal',...e.goal.map(F)],['Predicted output',...(m===6?e.truth[m]:e.prediction[m]).map(F)],['Actual output',...e.truth[m].map(F)],['Score by channel',...e.truth[m].map((x,i)=>F(x*e.goal[i]))]])
 $('stats').innerHTML=table(['Method','Mean score','Direction and size'],K.map((k,i)=>{
 const x=A.reduce((s,a)=>s+a.mean[i],0)/A.length
 return [k,F(x),'<div style="width:200px;background:linear-gradient(to right,transparent 49.5%,#aaa 50%,transparent 50.5%)"><div style="height:10px;background:'+(x<0?'#cf8044':'#20786d')+';margin-left:'+(50+Math.min(x,0)*60)+'%;width:'+Math.abs(x)*60+'%"></div></div>']}))
}
for(const id of ['item','sample','stream','method'])$(id).onchange=draw
draw()
