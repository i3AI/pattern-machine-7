const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Durable','Frozen','Local','Zero','Copy','Previous','Mean','Pooled','Paused'],S=['Motion 1','Python 1','Motion 2','Python 2','New rule','Forward','Linear','Reverse'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('visit',S);options('sample',['First','Third','Last'])
function draw(){
 const r=R[+$('run').value],i=+$('visit').value,e=r.examples[3*i+(+$('sample').value)]
 const chart=k=>'<div style="display:flex;align-items:end;height:50px;background:#eee">'+r.visits[i].map((a,j)=>'<span title="Block '+(j+1)+' · '+F(a[k])+'" style="flex:1;margin-right:1px;height:'+Math.min(100,50*a[k])+'%;background:'+(r.events.some(t=>t[0]===i&&t[1]===j)?'#ae461b':'#176c61')+'"></span>').join('')+'</div>'
 $('trace').innerHTML='<p>Measured error per block. Orange marks a memory write by Durable. Bar heights cap at 2.</p>'+[0,5,7].map(k=>K[k]+chart(k)).join('')+
 '<p>Block '+(e.k+1)+' · input with constant ['+v(e.x)+']. Actual reading ['+v(e.y)+'].</p>'+
 table(['Model','Forecast'],e.pred.map((p,k)=>[K[k],v(p)]))+
 '<details><summary>16 observed pairs</summary>'+table(['Previous','Next'],e.seen.map((a,k)=>[v(a),v(e.truth[k])]))+'</details>'+
 '<details><summary>Higher inputs and weights</summary><p>Weights ['+v(e.p)+']</p>'+table(['Older slopes','Newer slopes'],e.history[0].map((s,k)=>[v(s),v(e.history[1][k])]))+'</details>'
}
for(const id of ['run','visit','sample'])$(id).onchange=draw;draw()
const avg=(key,i,k)=>F(R.reduce((s,r)=>s+r[key][i][k],0)/R.length)
$('scores').innerHTML=table(['Model','Motion','Python',...S.slice(4).map(k=>k+' · early')],K.map((k,j)=>[k,...[0,1].map(i=>j===8?'—':avg('domains',i,j)),...[0,1,2,3].map(i=>avg('early',i,j))]))
