const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Global','Recent','Frozen','Label','Known','Zero','Frozen best','Oldest','Oldest best','Pool','Pool best'],S=['Linear','Forward','Reverse'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('sample',['First','Second','Last'])
function draw(){
 const r=R[+$('run').value],i=+$('visit').value,d=r.examples[3*i+(+$('sample').value)],e=d.prior
 const marks=k=>'<div style="display:flex;align-items:end;height:36px;background:#eee">'+r.log.map((a,t)=>'<span title="Visit '+(a[0]+1)+' · block '+(a[2]+1)+'" style="flex:1;height:'+(a[k]?100:6)+'%;background:'+(a[0]===i?'#b34920':'#176c61')+'"></span>').join('')+'</div>'
 $('trace').innerHTML='<p>Tall marks show admissions, including the initial six. Orange marks the selected visit.</p>Oldest · '+r.events[0].length+' removals'+marks(14)+'Pool · '+r.events[1].length+' merges'+marks(19)+
 '<p>Block '+(e.k+1)+' · previous reading ['+v(e.x)+']. Actual next reading ['+v(e.target)+'].</p>'+
 table(['Predictor','Next reading'],[...e.out,...d.models.map(m=>m.pred)].map((p,j)=>[K[j<6?j:j===6?7:9],v(p)]))+
 [e,...d.models].map((m,j)=>'<details><summary>'+['Frozen','Oldest','Pool'][j]+' weights and component outputs</summary>'+table(['Input','Weight','Forecast'],m.stored.map((s,k)=>[k?'Slot '+k:'Recent',F(m.weights[k]),v(s[0].map((_,u)=>e.x.reduce((a,b,l)=>a+b*s[l][u],0)))]))+'</details>').join('')+
 '<details><summary>Inputs to the upper learner</summary>'+[e.a,e.b].map((s,k)=>table([k?'Newer':'Older','Slopes'],s.map((a,l)=>[l+1,v(a)]))).join('')+'</details>'
}
function reset(){options('visit',R[+$('run').value].examples.filter((a,i)=>i%3===0).map(e=>(e.prior.i+1)+' · '+S[e.prior.j]));draw()}
$('run').onchange=reset;$('visit').onchange=$('sample').onchange=draw;reset()
$('scores').innerHTML=table(['Model','Return · first','Return · early',...S.map(t=>t+' · late')],K.map((name,i)=>[name,F(R.reduce((s,r)=>s+r.log.filter(a=>a[0]>=3&&a[2]===0).reduce((a,b)=>a+b[[4,5,6,7,8,9,10,11,12,16,17][i]],0)/9,0)/R.length),...[-1,0,1,2].map(j=>F(R.reduce((u,r)=>u+(j<0?r.early[i]:r.late[j][i]),0)/R.length))]))
