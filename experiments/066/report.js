const $=id=>document.getElementById(id),rows=DATA.rows;
const names={nested:'Nested',repeat:'Repeated',parallel:'Parallel',single:'Single predictive',agreement:'Agreement',pooled:'Pooled',given:'Given',nestedChange:'Nested fixed change',parallelChange:'Parallel fixed change'};
for(const k of ['nested','parallel','repeat','single'])names[k+'Best']=names[k]+' · test diagnostic';
const colors=['Red','Blue','Green'],ink=['#b93b26','#325caa','#147660'];
$('trial').innerHTML=rows.map((r,i)=>'<option value="'+i+'">'+r.seed+'</option>').join('');$('trial').value='0';
function draw(){
 const data=rows.map(r=>r[$('world').value][$('wiring').value]),r=data[$('trial').value],i=$('assignment').value-1,j=$('item').value-1;
 const table=(head,lines)=>'<div class="scroll"><table><tr>'+head.map(k=>'<th>'+k+'</th>').join('')+'</tr>'+lines.map(a=>'<tr>'+a.map(k=>'<td>'+k+'</td>').join('')+'</tr>').join('')+'</table></div>';
 const pair=([a,b,c])=>'<span style="display:inline-block;padding:6px;margin:3px;color:white;background:'+ink[c]+'">'+a+' ↔ '+b+' · '+colors[c]+'</span>';
 $('demo').innerHTML=r.train[i].map(pair).join('')+'<p>Test pair and observed response '+pair(r.test[i][j])+'</p>'+table(['Method',...colors],Object.entries(names).map(([k,l])=>[l,...r.models[k].examples[i][j].map(v=>(v*100).toFixed(1)+'%')]));
 $('stats').innerHTML=table(['Method','Balanced','Overall','Same switch','Family only','Unrelated'],Object.entries(names).map(([k,l])=>[l,...['balanced','average',0,1,2].map(f=>(data.reduce((s,t)=>s+(typeof f==='number'?t.models[k].parts[f]:t.models[k][f]),0)/data.length).toFixed(4))]));
}
for(const k of ['trial','wiring','assignment','item','world'])$(k).onchange=draw;
draw();
