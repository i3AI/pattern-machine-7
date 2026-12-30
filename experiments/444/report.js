const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Global','Recent','Bank','Label','Known','Zero'],S=['Linear','Forward','Reverse'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('sample',['First','Second','Last'])
function draw(){
 const r=R[+$('run').value],i=+$('visit').value,e=r.examples[3*i+(+$('sample').value)]
 $('trace').innerHTML='<p>Six saved fits, in the order admitted. Each color shows which rule was active at storage. Only the evaluator sees those names.</p><div style="display:flex;flex-wrap:wrap;gap:4px">'+r.admit.map(([a,j,k])=>'<div style="color:white;padding:8px;background:'+['#176c61','#8c491b','#365d94'][j]+'">'+S[j]+'<br>Visit '+(a+1)+' · '+(k+1)+'</div>').join('')+'</div>'+
 '<p>Block '+(e.k+1)+' · prior reading ['+v(e.x)+']. Actual next reading ['+v(e.target)+'].</p>'+
 table(['Model','Forecast'],K.map((k,j)=>[k,v(e.out[j])]))+
 table(['Bank input','Weight','First row of predicted transformation'],e.stored.map((s,k)=>[k?'Slot '+k:'Recent',F(e.weights[k]),v(s[0])]))+
 '<details><summary>Input tables for the rule fits</summary>'+[e.a,e.b].map((z,n)=>table([n?'Newer':'Older','Slopes'],z.map((a,k)=>[k+1,v(a)]))).join('')+'</details>'
}
function reset(){options('visit',R[+$('run').value].examples.filter((a,i)=>i%3===0).map(e=>(e.i+1)+' · '+S[e.j]));draw()}
$('run').onchange=reset;$('visit').onchange=$('sample').onchange=draw;reset()
$('scores').innerHTML=table(['Model','Return · early',...S.map(t=>t+' · late')],[...K,'Best saved'].map((name,i)=>[name,...[-1,0,1,2].map(j=>F(R.reduce((u,r)=>u+(j<0?r.early[i]:r.late[j][i]),0)/R.length))]))
