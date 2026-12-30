const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=R[0].names,F=x=>x.toFixed(4),v=x=>x.map(F).join(', ')
options('domain',['Motion','Python']);options('shuffle',['Original','Shuffled']);options('lead',['One block','Four blocks']);options('window',Array.from({length:8},(_,i)=>i+1));options('model',K)
function grid(s){return '<div style="display:grid;grid-template-columns:repeat(8,1fr);gap:2px">'+s.map(w=>'<span style="font-size:11px;text-align:center;padding:5px 0;background:rgba('+(w>=0?'26,140,115':'178,84,33')+','+Math.min(.85,Math.abs(w)/2)+')">'+w.toFixed(2)+'</span>').join('')+'</div>'}
function draw(){
 const r=R[2*+$('domain').value+(+$('shuffle').value)],h=+$('lead').value,k=+$('window').value,m=+$('model').value,e=r.examples[8*h+k],s=e.scores[m]
 $('trace').innerHTML='<p>Origin block '+(e.i+1)+'. Standardized values are green above average and orange below. The first row gives channel means. The remaining rows give adjacent products.</p><div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:15px">'+[e.pred[m],...e.target].map((a,i)=>'<div>'+(i?'Candidate '+i+' · similarity '+F(s[i-1]):K[m]+' forecast')+grid(a)+'</div>').join('')+'</div>'+
 '<p>Correct candidate '+(1+e.side)+'. '+(s[0]===s[1]?'Tie.':'Selected candidate '+(s[0]>s[1]?1:2)+'.')+'</p>'+
 '<details><summary>Message or baseline input</summary><p style="overflow-wrap:anywhere">'+v(e.codes[m])+'</p></details><details><summary>Original input block</summary>'+table(['Reading','Sensors'],e.block.map((a,i)=>[i+1,v(a)]))+'</details>'
}
for(const id of ['domain','shuffle','lead','window','model'])$(id).onchange=draw;draw()
$('scores').innerHTML=table(['Method','Motion +1','Motion +4','Python +1','Python +4'],K.map((k,i)=>[k,...[R[0],R[2]].flatMap(r=>r.acc.map(z=>(z[i]*100).toFixed(1)+'%'))]))
