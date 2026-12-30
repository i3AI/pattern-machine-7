const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Predictive','Last','Random','Flat','Full','Uniform'],F=x=>x.toFixed(2)
options('seed',R.map(r=>r.seed));options('method',K.slice(0,3));options('time',['Before change','64 after change','2,047 after change','1,024 after restoration']);options('length',[4,6]);options('sample',['First','Second','Largest excess error'])
$('time').value='2';$('length').value='1'
function draw(){
 const [k,m,t,h,s]=['seed','method','time','length','sample'].map(id=>+$(id).value)
 const r=R[k],b=r.blocks[t][h],e=b.samples[s],route=(v,n)=>v.toString(4).padStart(n,'0').split('').map(i=>'ABCD'[i]).join(''),vec=a=>a.map(F).join(' ')
 $('tiles').innerHTML=r.groups[m].map((g,j)=>'<div style="display:flex;gap:6px;margin:6px">'+g.map(v=>'<span style="padding:8px 4%;border:1px solid #28756c;border-radius:6px;'+(v===r.rep[m][j]?'color:white;background:#155950':'')+'">'+route(v,2)+'</span>').join('')+'</div>').join('')
 $('io').innerHTML='<p>'+r.commands.map((a,i)=>'ABCD'[i]+' '+a.map((v,l)=>v?(v>0?'+':'−')+(l+1):'').filter(Boolean).join(' ')).join(' / ')+'</p><p>Input · '+e.x.map(x=>x?F(x):'?').join(' ')+'<br>Target · '+vec(e.goal)+'<br>Hidden route · '+route(e.target,b.H)+'</p>'+table(['Planner','Route','Predicted readings','Measured readings','Error'],K.slice(0,5).map((v,i)=>[v,route(e.choice[i],b.H),vec(e.pred[i]),vec(e.actual[i]),F(e.loss[i])]))
 $('graph').innerHTML=table(['Method','Selected time','Later average','Later difference'],K.map((v,i)=>{const [a,l,u]=S.delta[h][i],x=S.mean[t][h][i];return [v,F(x)+'<br><meter min="0" max="100" value="'+x+'"></meter>',F(S.late[h][i]),i?F(a)+' ['+F(l)+', '+F(u)+']':'—']}))
}
for(const id of ['seed','method','time','length','sample'])$(id).onchange=draw
draw()
