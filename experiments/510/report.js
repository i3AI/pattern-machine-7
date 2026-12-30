const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Feedback','Unrelated','Cycle','Told','Common'],F=x=>x.toFixed(2),V=x=>x.map(F).join(' ')
options('seed',R.map(r=>r.seed));options('visit',['First source','Second source','First source again']);options('sample',['Earlier','Last','Largest loss']);options('period',['First 256','Last 1,024','Whole visit']);$('period').value='1';options('aggregate',['All three','Selected visit'])
function draw(){
 const [k,j,b,p,a]=['seed','visit','sample','period','aggregate'].map(id=>+$(id).value)
 const r=R[k],block=r.blocks[j],e=block.samples[b],z=a?j:3
 $('io').innerHTML='<p>Step '+e.t+' · common values '+V(e.common)+'<br>Shared forecast · '+V(e.shared)+'<br>Shared outcome · '+V(e.answer)+'<br>Last error returned from step '+e.feedback_t+' · '+V(e.feedback)+'<br>Unrelated error · '+V(e.other)+'</p>'+table(['Source','Detail values','Feedback score','Unrelated score'],e.detail.map((v,i)=>[i+1,V(v),F(e.scores[0][i]),F(e.scores[1][i])]))+'<p>Private outcome from source '+(1+e.truth)+' · '+V(e.target)+'</p>'+table(['Method','Source','Private forecast','Error'],K.map((v,i)=>[v,i===4?'—':1+e.picks[i],V(e.output[i]),e.loss[i].toFixed(4)]))
 const fmt=x=>F(x[0])+' ['+F(x[1])+', '+F(x[2])+']'
 $('graph').innerHTML=table(['Method','Mean error','Right source','Feedback saving (%)'],K.map((v,i)=>[v,S.cost[z][p][i].toFixed(4),i===4?'—':F(S.hit[z][p][i]*100)+'%',i?fmt(S.effects[z][p][i]):'—']))
 $('strip').innerHTML='<p>Target · source '+(block.truth+1)+'</p>'+K.slice(0,4).map((v,i)=>'<p>'+v+'</p><div style="display:grid;grid-template-columns:repeat(32,1fr);gap:2px">'+r.choices.slice(j*64,j*64+64).map(a=>'<span style="background:'+(a[i]===block.truth?'#11695e':'#ad4c1c')+';color:white;font-size:10px;text-align:center;padding:3px 0">'+(a[i]+1)+'</span>').join('')+'</div>').join('')
}
for(const id of ['seed','visit','sample','period','aggregate'])$(id).onchange=draw
draw()
