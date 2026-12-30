const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const rows=DATA.rows,W=['ring','stock','register','dial'],K=Object.keys(rows[0].ring.models),gs=[1,32,33,64,65,96],f=x=>Math.abs(x)<1e-8?'0':x.toFixed(5)
options('world',W);options('item',rows.map(r=>r.seed));options('goal',gs);$('goal').value='2'
function draw(){
let w=W[+$('world').value],r=rows[+$('item').value][w],t=+$('state').value,i=+$('goal').value,m=r.models.two,a=m.ids.map(j=>m.sizes[j][0]),mx=Math.max(...a)
$('demo').innerHTML='<svg viewBox="0 0 768 116" width="100%">'+a.map((v,j)=>'<rect x="'+(j*8)+'" width="7" y="'+(110-104*v/mx)+'" height="'+(104*v/mx)+'" fill="'+(j===gs[i]-1?'#ef9926':'#237d79')+'"/>').join('')+'</svg><p>First refinement '+m.history.join(' → ')+' · Peak '+mx+' groups · Selected '+a[gs[i]-1]+' groups</p><p style="overflow-wrap:anywhere">'+r.inputs[i].join('')+'</p>'+table(['Method','Group','Predicted A / B','Press','Actual A / B'],K.map(k=>{let e=r.models[k].cases[i],g=e.mapping[t];return [k,g+1,e.q[g].map(f).join(' / '),'AB'[e.action[t]],e.target[t].map(f).join(' / ')]}))
$('stats').innerHTML=table(['Method','Lost reward','Total work','Checks','Stored','Pairs'],K.map(k=>{let d=rows.map(x=>x[w].models[k]);return [k,f(d.reduce((s,z)=>s+z.regret[1],0)/d.length),...['cost','checks','stored','pairs'].map(c=>Math.round(d.reduce((s,z)=>s+z[c],0)/d.length))]}))
}
function resetState(){options('state',Array.from({length:rows[0][W[+$('world').value]].n},(_,i)=>i+1));draw()}
$('world').onchange=resetState;for(let id of ['goal','state','item'])$(id).onchange=draw;resetState()
