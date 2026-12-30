const $=id=>document.getElementById(id),rows=DATA.rows;
const names={refined:'Refined',initial:'Initial',raw:'Raw',three:'Last three',suffix:'Suffix',tree:'Tree',given:'Given'};
$('trial').innerHTML=rows.map((r,i)=>'<option value="'+i+'">'+r.seed+'</option>').join('');$('trial').value='0';
const bits=(n,k=8)=>n.toString(2).padStart(k,'0');
function draw(){
 const w=rows[$('trial').value],data=rows.map(r=>r.runs[$('size').value]),r=data[$('trial').value],i=$('item').value-1,j=$('bonus').value-1;
 const table=(head,lines)=>'<div class="scroll"><table><tr>'+head.map(k=>'<th>'+k+'</th>').join('')+'</tr>'+lines.map(a=>'<tr>'+a.map(k=>'<td>'+k+'</td>').join('')+'</tr>').join('')+'</table></div>';
 const h=r.history[i],m=r.models.refined.map;
 $('demo').innerHTML='<p>Number of states after each split round · '+r.trace.join(' → ')+'</p><svg style="width:100%" viewBox="0 0 720 84">'+bits(h).split('').map((b,k)=>'<circle cx="'+(42+k*90)+'" cy="42" r="36" fill="'+(b==1?'#007973':'#dfe7e6')+'"/><text text-anchor="middle" x="'+(42+k*90)+'" y="49" font-size="20" fill="'+(b==1?'white':'#213543')+'">'+b+'</text>').join('')+'</svg><p>State '+m[h]+' · if off go to '+m[2*h%256]+' · if on go to '+m[(2*h+1)%256]+'. Actual next bit '+r.actual[i]+'. True chance on '+100*r.probability[i]+'%.</p><p>Separate reward query '+bits(w.query[j])+' · true answer '+w.target[j]+'</p><details><summary>32 observed rewards</summary><p>'+w.train.map(([k,v])=>bits(k)+' → '+v).join(', ')+'</p></details>'+table(['Method','Chance on','Chance of reward'],Object.entries(names).map(([k,l])=>[l,...[r.models[k].samples[i],r.models[k].bonus[j]].map(x=>(x*100).toFixed(2)+'%')]));
 $('stats').innerHTML=table(['Method','States','Conflict','Forecast','Rare','Related','Independent'],Object.entries(names).map(([k,l])=>[l,...['size','conflict','error','rare','transfer','null'].map(f=>(data.reduce((s,t)=>s+t.models[k][f],0)/data.length).toFixed(f=='size'?2:5))]));
}
for(const k of ['trial','size','item','bonus'])$(k).onchange=draw;
draw();
