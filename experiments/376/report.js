const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Repeated','Mean','Product','Shuffle','Known','Flat','Truth'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', '),cells=['Flight','Panel']
options('item',R.map(r=>r.seed))
options('world',cells)
options('sample',['2592','2692','2892','Largest Repeated error'])
function draw(){
 const d=+$('world').value,r=R[+$('item').value],e=r.rows[d].examples[+$('sample').value],m=Math.max(...e.series.map(Math.abs))
 $('demo').textContent='Group '+e.k+' · Command '+F(e.cmd)+' · Rule '+(e.sign>0?'repeat':'alternate')+' · Correct motor response '+F(e.truth)
 $('chart').innerHTML='<svg viewBox="0 0 660 140" width="100%" role="img" aria-label="Lower states and hidden switch">'+e.balance.map((v,i)=>'<rect x="'+20*i+'" width="19" height="24" fill="'+(v>0?'#187457':'#c35b12')+'"/>').join('')+'<path d="M0 83H660" stroke="#999"/><polyline stroke="#225b88" stroke-width="2" fill="none" points="'+e.series.map((v,i)=>(i*20+10)+','+(83-50*v/m)).join(' ')+'"/></svg>'
 $('inputs').innerHTML=table(['Stage','Input','Prediction','Target'],[['Lower · last trial',vec(e.x),vec(e.base),vec(e.result)],['Upper · final transition',F(e.series[31]),F(e.upper),F(e.series[32])]])+'<details><summary>Flat input vector</summary><p>'+vec(e.codes[5])+'</p></details>'
 $('pairs').innerHTML=table(['Model','Message','Prediction','Target','Squared error'],K.map((k,j)=>[k,j===5?e.codes[j].length+' values':vec(e.codes[j]),F(e.pred[j]),F(e.truth),F(e.loss[j])]))
 $('stats').innerHTML=table(['Method',...cells],K.map((label,i)=>[label,...cells.map((_,j)=>F(R.reduce((s,a)=>s+a.rows[j].score[i],0)/R.length))]))
}
for(const id of ['item','world','sample'])$(id).onchange=draw
draw()
