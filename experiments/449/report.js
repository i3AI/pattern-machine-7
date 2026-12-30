const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Frozen','Neutral','Belief','Evidence','Privileged','Local'],S=['New 1','Linear','New 2','Forward','New 3','Reverse'],W=['original','unequal'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('world',['Equal gains','Unequal gains']);options('visit',S);options('sample',['First','17th','Last'])
function draw(){
 const key=W[+$('world').value],r=R[+$('run').value][key],i=+$('visit').value,e=r.examples[3*i+(+$('sample').value)]
 const chart=k=>'<div style="display:flex;align-items:end;height:45px;background:#eee">'+r.log[i].map((a,j)=>'<span title="Block '+(j+1)+' · '+F(a[k])+'" style="flex:1;height:'+100*a[k]+'%;margin-right:1px;background:'+(j===e.t%48?'#b34920':'#176c61')+'"></span>').join('')+'</div>'
 $('trace').innerHTML='<p>Weight assigned to the new alternative in each block. Orange marks the selected block.</p>Belief'+chart(7)+'Evidence'+chart(8)+
 '<details><summary>16 pairs available for inference</summary>'+table(['Input','Output'],e.seen.map((x,i)=>[v(x),v(e.truth[i])]))+'</details>'+
 '<p>Input ['+v(e.x)+']. Actual withheld reading ['+v(e.target)+'].</p>'+
 table(['Model','Forecast'],K.map((k,j)=>[k,v(e.pred[j])]))+
 '<details><summary>Upper inputs and alternative weights</summary>'+e.history.map(([a,b],j)=>'<p>'+K[j]+' · weights ['+v(e.weights[j])+']</p>'+table(['Earlier slopes','Later slopes'],a.map((s,k)=>[v(s),v(b[k])]))).join('')+'</details>'
}
for(const id of ['run','world','visit','sample'])$(id).onchange=draw;draw()
function avg(key,k,start,end){return F(R.reduce((s,r)=>s+[0,2,4].reduce((t,i)=>t+r[key].log[i].slice(start,end).reduce((u,a)=>u+a[k],0)/(end-start),0)/3,0)/R.length)}
$('scores').innerHTML=table(['Model','Equal · early','Equal · late','Unequal · early','Unequal · late'],K.map((k,j)=>[k,...W.flatMap(w=>[avg(w,j,0,8),avg(w,j,32,48)])]))
