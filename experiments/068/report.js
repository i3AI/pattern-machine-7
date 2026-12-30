const $=id=>document.getElementById(id),rows=DATA.rows;
const names={top:'Most common',step:'Fresh',fixed:'Fixed',select:'Best on short sequences',mix:'Mixture',informed:'Informed mixture'};
const colors=['Red','Blue','Green'],ink=['#b84531','#325caa','#147660'];
$('trial').innerHTML=rows.map((r,i)=>'<option value="'+i+'">'+r.seed+'</option>').join('');$('trial').value='0';
function draw(){
 const worlds=rows.map(r=>r[$('world').value]),w=worlds[$('trial').value],h=$('length').value,t=w.tests[h],j=$('item').value-1,i=+$('start').value;
 const table=(head,lines)=>'<div class="scroll"><table><tr>'+head.map(k=>'<th>'+k+'</th>').join('')+'</tr>'+lines.map(a=>'<tr>'+a.map(k=>'<td>'+k+'</td>').join('')+'</tr>').join('')+'</table></div>';
 const seq=rows[$('trial').value].scripts[h][j],pct=v=>(v*100).toFixed(2)+'%';
 $('demo').innerHTML='<p>Mixture weights over 96 inspections. Red tracks most common, blue fresh and green fixed.</p><svg style="width:100%" viewBox="0 0 776 140">'+ink.map((color,k)=>'<polyline fill="none" stroke="'+color+'" stroke-width="3" points="'+w.weights.map((v,x)=>(4+8*x)+','+(136-132*v[k])).join(' ')+'"/>').join('')+'</svg><p>Final weights '+w.weights[96].map(pct).join(' · ')+'</p><p style="overflow-wrap:anywhere">'+colors[i]+' then '+seq.map(v=>v?'B':'A').join(' ')+'</p>'+table(['Model',...colors],[...Object.entries(names).map(([k,l])=>[l,...t.models[k].examples[j][i].map(pct)]),['True distribution',...t.truth[j][i].map(pct)]]);
 $('stats').innerHTML=table(['Model','Mean','Lowest','Highest'],Object.entries(names).map(([k,l])=>{const z=worlds.map(u=>u.tests[h].models[k].error);return [l,...[z.reduce((s,v)=>s+v)/z.length,Math.min(...z),Math.max(...z)].map(v=>v.toFixed(5))]}));
}
for(const k of ['trial','start','length','item','world'])$(k).onchange=draw;
draw();
