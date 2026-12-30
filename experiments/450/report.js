const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Frozen','Neutral','Temporary','Evidence','Privileged','Local','Durable','Stored only'],S=['New · first','Linear','New · return 1','Forward','New · return 2','Reverse'],W=['original','unequal'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('world',['Equal gains','Unequal gains']);options('visit',S);options('sample',['First','17th','Last'])
function draw(){
 const r=R[+$('run').value][W[+$('world').value]],j=+$('visit').value,e=r.examples[3*j+(+$('sample').value)],p=e.prior
 const chart=k=>'<div style="display:flex;height:56px;background:#eee;align-items:end">'+r.log[j].map((a,i)=>'<span title="Block '+(i+1)+' · '+F(a[k])+'" style="flex:1;margin-right:1px;background:'+(r.events.some(z=>z[0]===48*j+i)?'#a5431d':'#176c61')+';height:'+Math.min(100,50*a[k])+'%"></span>').join('')+'</div>'
 $('trace').innerHTML='<p>Error by block. Taller bars mean worse forecasts. Both charts cap at 2. Orange marks a memory write in Durable. This lifetime had '+r.events.length+' writes.</p>Temporary'+chart(2)+'Durable'+chart(6)+
 '<p>Block '+(e.t%48+1)+' · query input ['+v(p.x)+']. Actual withheld reading ['+v(p.target)+'].</p>'+
 table(['Model','Forecast'],[...p.pred,...e.pred].map((s,i)=>[K[i],v(s)]))+
 '<details><summary>Observed pairs for this estimate</summary>'+table(['Previous','Next'],p.seen.map((s,i)=>[v(s),v(p.truth[i])]))+'</details>'+
 '<details><summary>Durable alternatives</summary>'+table(['Source','Weight','Forecast before local correction'],e.maps.map((m,i)=>[i===6?'Temporary':'Slot '+(i+1),F(e.weights[i]),v(m[0].map((_,k)=>p.x.reduce((a,b,l)=>a+b*m[l][k],0)))]))+'</details>'+
 '<details><summary>Upper inputs for each path</summary>'+[...p.history,e.history].map(([a,b],i)=>'<p>'+(i===5?'Durable and Stored only':K[i])+'</p>'+table(['Earlier slopes','Later slopes'],a.map((s,k)=>[v(s),v(b[k])]))).join('')+'</details>'
}
for(const id of ['run','world','visit','sample'])$(id).onchange=draw;draw()
function avg(key,k,visits,start,end){return F(R.reduce((s,r)=>s+visits.reduce((t,i)=>t+r[key].log[i].slice(start,end).reduce((u,a)=>u+a[k],0)/(end-start),0)/visits.length,0)/R.length)}
$('scores').innerHTML=table(['Model','Equal · returns','Unequal · returns','Equal · earlier skills','Unequal · earlier skills'],K.map((k,j)=>[k,...W.map(w=>avg(w,j,[2,4],0,8)),...W.map(w=>avg(w,j,[1,3,5],32,48))]))
