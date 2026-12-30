const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Internal','Loop','Greedy','Additive','Command','Window','Ideal','Physics','Uniform'],F=x=>x.toFixed(2),times=['Before change','64 after change','2,047 after change','1,024 after restoration']
options('seed',R.map(r=>r.seed));options('time',times);options('length',[2,4]);$('length').value='1';options('sample',['First','Second','Largest extra error vs Greedy']);options('ch',[1,2,3,4,5,6,7,8])
function draw(){
 const t=+$('time').value,j=+$('ch').value,h=+$('length').value,r=R[$('seed').value].blocks[t][h],e=r.samples[$('sample').value],letters='ABCD'
 const plan=a=>a.toString(4).padStart(r.H,'0').split('').map(x=>letters[x]).join(' → ')
 $('io').innerHTML='<p>'+r.commands.map((x,i)=>letters[i]+' '+x.map((v,l)=>v?(v>0?'+':'−')+(l+1):'').filter(Boolean).join(' ')).join(' &nbsp; / &nbsp; ')+'</p><p>Available readings · '+e.x.map(v=>v?F(v):'?').join(' / ')+'<br>Goal · '+e.goal.map(F).join(' / ')+'</p>'+table(['Method','Plan','Predicted','Actual','Total error'],K.slice(0,8).map((k,i)=>[k,plan(e.choice[i]),F(e.pred[i][j]),F(e.actual[i][j]),F(e.loss[i])]))
 $('graph').innerHTML=table(['Method','Selected time','Settled average','Exact route at selected time'],K.map((k,i)=>{let v=S.mean[t][h][i];return [k,F(v)+'<br><meter min="-5" max="100" value="'+v+'"></meter>',F(S.settled[h][i]),i<8?F(100*R.reduce((a,z)=>a+z.blocks[t][h].exact[i],0)/24)+'%':'—']}))
}
for(const id of ['seed','time','length','sample','ch'])$(id).onchange=draw
draw()
