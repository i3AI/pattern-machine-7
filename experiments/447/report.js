const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Local','Open','Loop','Shape','Full','Zero'],S=['Linear','Forward','Reverse'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('sample',['First','Second','Middle','Last'])
function draw(){
 const r=R[+$('run').value],i=+$('visit').value,e=r.examples[4*i+(+$('sample').value)],z=r.log.filter(a=>a[0]===i+6)
 const chart=k=>'<div style="display:flex;align-items:end;height:55px;background:#eee">'+z.map(a=>'<span title="Block '+(a[2]+1)+' · '+F(a[k])+'" style="flex:1;margin-right:1px;height:'+Math.min(100,80*a[k])+'%;background:'+(a[2]===e.k?'#bb581b':'#176c61')+'"></span>').join('')+'</div>'
 $('trace').innerHTML='<p>Size of the table sent upward, measured on a common scale. Orange marks the selected block. The actual transformation has size 0.9.</p>'+['Open','Loop','Shape','Full'].map((k,j)=>k+chart(10+j)).join('')+
 '<details><summary>Observed pairs</summary>'+table(['Input','Reading'],e.seen.map((a,j)=>[v(a),v(e.truth[j])]))+'</details>'+
 '<p>Block '+(e.k+1)+' · input ['+v(e.x)+']. Withheld reading ['+v(e.target)+'].</p>'+
 table(['Model','Forecast','First row of local estimate'],K.map((k,j)=>[k,v(e.pred[j]),v(e.maps[j][0])]))+
 '<details><summary>Upper inputs and revised weights</summary>'+e.trace.map((t,j)=>'<p>'+K[j+1]+' · weights ['+v(t.p)+']</p>'+table(['Earlier slopes','Later slopes','Weighted forecast'],t.a.map((a,k)=>[v(a),v(t.b[k]),v(t.center[k])]))).join('')+'</details>'
}
function reset(){options('visit',R[+$('run').value].examples.filter((a,i)=>i%4===0).map(e=>(e.i+1)+' · '+S[e.j]));draw()}
$('run').onchange=reset;$('visit').onchange=$('sample').onchange=draw;reset()
const avg=(i,f)=>F(R.reduce((s,r)=>{let a=r.log.filter(f);return s+a.reduce((t,z)=>t+z[i+4],0)/a.length},0)/R.length)
$('scores').innerHTML=table(['Model','Overall','First','Middle','Last eight',...S],K.map((name,i)=>[name,...[a=>true,a=>a[2]===0,a=>a[2]===Math.floor(a[3]/2),a=>a[2]>=a[3]-8,...S.map((k,j)=>a=>a[1]===j)].map(f=>avg(i,f))]))
