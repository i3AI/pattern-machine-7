const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Local','Open','Loop','Size','Geometry','Exact','Separate','Full'],S=['Linear','Forward','Reverse'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', '),W=['original','unequal']
options('run',R.map(r=>r.seed));options('world',['Equal gains','Unequal gains']);options('sample',['First','Middle','Last'])
function draw(){
 const key=W[+$('world').value],r=R[+$('run').value][key],e=r.examples[3*+$('visit').value+(+$('sample').value)]
 function grid(m){return '<div style="display:grid;grid-template-columns:repeat(8,1fr);gap:2px">'+m.flat().map(w=>'<span style="padding:4px 0;text-align:center;font-size:11px;background:rgba('+(w>=0?'27,135,120':'180,90,40')+','+Math.min(1,Math.abs(w))+')">'+w.toFixed(2)+'</span>').join('')+'</div>'}
 $('trace').innerHTML='<p>Output gain matrices. Green shows positive entries, orange negative. Darker colors indicate larger magnitudes. Relative error in the estimated products of columns is '+(100*r.error).toFixed(1)+'%.</p><div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px"><div>True'+grid(r.d)+'</div><div>Estimated'+grid(r.hat)+'</div></div>'+
 '<details><summary>Observed pairs</summary>'+table(['Input','Reading'],e.seen.map((a,j)=>[v(a),v(e.truth[j])]))+'</details>'+
 '<p>Block '+(e.k+1)+' · input ['+v(e.x)+']. Withheld reading ['+v(e.target)+'].</p>'+
 table(['Model','Forecast','First row of local estimate'],K.map((k,j)=>[k,v(e.pred[j]),v(e.maps[j][0])]))+
 '<details><summary>Upper inputs and revised weights</summary>'+e.trace.map((t,j)=>'<p>'+K[j+1]+' · weights ['+v(t.p)+']</p>'+table(['Earlier slopes','Later slopes','Weighted forecast'],t.a.map((a,k)=>[v(a),v(t.b[k]),v(t.center[k])]))).join('')+'</details>'
}
function reset(){options('visit',R[+$('run').value].original.examples.filter((a,i)=>i%3===0).map(e=>(e.i+1)+' · '+S[e.j]));draw()}
$('run').onchange=reset;$('world').onchange=$('visit').onchange=$('sample').onchange=draw;reset()
$('scores').innerHTML=table(['Model','Equal gains','Unequal gains'],K.map((name,i)=>[name,...W.map(w=>F(R.reduce((a,r)=>a+r[w].avg[i],0)/R.length))]))
