const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Adaptive','Equal','Shift','Mix','Persistent'],F=x=>x.toFixed(2),V=x=>x.map(F).join(' '),route=v=>v.toString(4).padStart(4,'0').split('').map(i=>'ABCD'[i]).join('')
options('kind',['Returning','New']);options('seed',R.slice(0,24).map(r=>r.seed));options('visit',[1,2,3,4]);options('step',[128,512,960]);$('step').value='1'
options('period',['512 and 960','128','512','960']);options('sample',['First goal','Largest excess error of Mix over Adaptive'])
function draw(){
 const [d,k,j,t,p,s]=['kind','seed','visit','step','period','sample'].map(id=>+$(id).value)
 const b=R[24*d+k].blocks[3*j+t],e=b.samples[s],z=S[p]
 $('io').innerHTML='<p>'+b.commands.map((a,i)=>'ABCD'[i]+' '+a.map((v,l)=>v?(v>0?'+':'−')+(l+1):'').filter(Boolean).join(' ')).join(' / ')+'</p><p>Input · '+e.x.map(v=>v?F(v):'?').join(' ')+'<br>Goal · '+V(e.goal)+'<br>Hidden route · '+route(e.target)+'</p>'+table(['Method','Plan','Predicted endpoint','Actual endpoint','Error'],K.map((v,i)=>[v,route(e.choice[i]),V(e.pred[i]),V(e.actual[i]),F(e.loss[i])]))
 $('weights').innerHTML=table(['Model or block ending','Share of trust'],b.w.map((w,i)=>[i?i*1024:'Adaptive','<meter min="0" max="1" value="'+w+'"></meter> '+F(100*w)+'%']))
 $('graph').innerHTML=table(['Method','Returning','New'],K.map((v,i)=>[v,...z.score.map(a=>'<meter min="0" max="100" value="'+a[i]+'"></meter> '+F(a[i]))]))
 const fmt=x=>F(x[0])+' ['+F(x[1])+', '+F(x[2])+']'
 $('comp').innerHTML=table(['Difference in points','Returning','New'],[0,1,2,4].map(i=>[i===4?'Persistent − Mix':'Mix − '+K[i],...z.effects.slice(0,2).map(a=>fmt(a[i]))]))
}
for(const id of ['kind','seed','visit','step','period','sample'])$(id).onchange=draw
draw()
