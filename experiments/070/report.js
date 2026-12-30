const $=id=>document.getElementById(id),rows=DATA.rows;
const names={tied:'Compact tied',refined:'Refined',leaf:'Leaf alone',window:'Full window',raw:'Raw',three:'Last three',direct:'Direct',given:'Given'};
$('trial').innerHTML=rows.map((r,i)=>'<option value="'+i+'">'+r.seed+'</option>').join('');$('trial').value='0';
const bits=(n,k=8)=>n.toString(2).padStart(k,'0');
function draw(){
 const w=rows[$('trial').value],data=rows.map(r=>r[$('world').value][$('size').value]),r=data[$('trial').value],i=$('item').value-1,j=+$('question').value;
 const table=(head,lines)=>'<div class="scroll"><table><tr>'+head.map(k=>'<th>'+k+'</th>').join('')+'</tr>'+lines.map(a=>'<tr>'+a.map(k=>'<td>'+k+'</td>').join('')+'</tr>').join('')+'</table></div>';
 const h=r.history[i],m=r.models.tied.map;
 $('demo').innerHTML='<p>Number of states after each split round · '+r.trace.join(' → ')+'</p><svg style="width:100%" viewBox="0 0 720 84">'+bits(h).split('').map((b,k)=>'<circle cx="'+(42+k*90)+'" cy="42" r="36" fill="'+(b==1?'#007973':'#dfe7e6')+'"/><text text-anchor="middle" x="'+(42+k*90)+'" y="49" font-size="20" fill="'+(b==1?'white':'#213543')+'">'+b+'</text>').join('')+'</svg><p>State '+m[h]+' · if off go to '+m[2*h%256]+' · if on go to '+m[(2*h+1)%256]+'. Observed answer '+r.actual[j][i]+'. True probability '+(r.truth[j][i]*100).toFixed(3)+'%.</p>'+table(['Method','Probability'],Object.entries(names).map(([k,l])=>[l,(100*r.models[k].examples[j][i]).toFixed(3)+'%']));
 $('stats').innerHTML=table(['Method','States','Probability error','Outcome error','Rare error'],Object.entries(names).map(([k,l])=>[l,...['size','distance','error','rare'].map(f=>(data.reduce((s,t)=>s+(['distance','error'].includes(f)?t.models[k][f][j]:t.models[k][f]),0)/data.length).toFixed(f=='size'?2:7))]));
}
for(const k of ['trial','size','item','world','question'])$(k).onchange=draw;
draw();
