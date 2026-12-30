const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Response','Linear','Frozen','Motor','Known'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('phase',['Initial','Turning','Inverted','Returning']);options('sample',['First','Highest Response cost']);options('method',K);options('tick',Array.from({length:32},(_,i)=>i+1));$('phase').value='2';$('tick').value='31'
function draw(){
 const j=+$('phase').value,h=+$('tick').value,m=+$('method').value,e=R[+$('item').value].examples[2*j+(+$('sample').value)],a=e.trace[m],xs=e.trace.map(t=>t[h])
 const path=[a[0].slice(0,2),...a.map(v=>v.slice(8,10))],scale=125/Math.max(1.25,...path.flat().map(Math.abs)),X=v=>160+scale*v[0],Y=v=>150-scale*v[1]
 $('plot').innerHTML='<svg viewBox="0 0 320 300" style="width:100%;max-width:400px;background:#f4f7f8" aria-label="Recorded path, target and selected position"><path d="M0 150H320 M160 0V300" stroke="#bdc8d3"/><circle cx="'+X(e.goal)+'" cy="'+Y(e.goal)+'" r="'+.2*scale+'" fill="#f9d3b7" stroke="#bb5420"/><polyline points="'+path.map(v=>X(v)+','+Y(v)).join(' ')+'" stroke="#126960" stroke-width="2" fill="none"/><circle cx="'+X(path[h+1])+'" cy="'+Y(path[h+1])+'" r="5" fill="#153e85"/></svg>'
 $('demo').textContent='Orange target area, green path, blue position after the selected move. Scale fits each path. Target ['+vec(e.goal)+']. Display rotation '+(e.angle[h]*180/Math.PI).toFixed(1)+'°.'
 $('pairs').innerHTML=table(['Agent','Command','Resulting position','Target','Cost'],K.map((k,i)=>[k,vec(xs[i].slice(6,8)),vec(xs[i].slice(8,10)),vec(e.goal),F(e.loss[i][h][0])]))
 $('inputs').innerHTML=table(['Agent','Display','Estimated position','True position before move','Predicted next reading','Actual next reading'],K.map((k,i)=>[k,vec(xs[i].slice(2,4)),vec(xs[i].slice(4,6)),vec(xs[i].slice(0,2)),i<3?vec(xs[i].slice(12,14)):"—",vec(xs[i].slice(10,12))]))
 $('stats').innerHTML=table(['Method','Cost','Position error','Energy','Late success','Forecast error'],K.map((k,i)=>[k,...[0,1,2,3,4].map(t=>{const v=R.reduce((s,u)=>s+u.score[j][i][t],0)/R.length;return t===4&&i>=3?"—":t===3?(100*v).toFixed(1)+'%':F(v)})]))
}
for(const id of ['item','phase','sample','method','tick'])$(id).onchange=draw
draw()
