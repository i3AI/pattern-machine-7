const $=id=>document.getElementById(id),rows=DATA.rows;
const names={feedback:'Feedback',local:'Local',rotate:'Rotation',full:'Full',given:'Given'};
$('trial').innerHTML=rows.map((r,i)=>'<option value="'+i+'">'+r.seed+'</option>').join('');$('trial').value='0';
$('item').innerHTML=Array.from({length:24},(_,i)=>'<option value="'+i+'">'+(i+1)+'</option>').join('');$('item').value='20';
const word=n=>n?n.toString(2).slice(1):'—';
function draw(){
 const data=rows.map(r=>r[$('world').value]),w=data[$('trial').value],i=+$('item').value,r=w.examples[i];
 const table=(head,lines)=>'<div class="scroll"><table><tr>'+head.map(k=>'<th>'+k+'</th>').join('')+'</tr>'+lines.map(a=>'<tr>'+a.map(k=>'<td>'+k+'</td>').join('')+'</tr>').join('')+'</table></div>';
 const chart=k=>'<p>'+names[k]+'</p><svg viewBox="0 0 768 28" style="width:100%">'+w.models[k].blocks.map((b,h)=>'<rect x="'+(h*32+2)+'" y="2" width="28" height="24" stroke-width="3" stroke="'+(h==i?'#202433':'none')+'" fill="'+(b.exact?'#007973':b.parent?'#e9b660':'#dfe7e6')+'"><title>Block '+(h+1)+' · '+b.path.map(word).join(' then ')+'</title></rect>').join('')+'</svg>';
 $('demo').innerHTML='<p>One square per block. Teal means both patterns matched, gold means only the first matched and gray means neither first pattern nor pair matched. Dark outline marks your block. Reference patterns '+w.key.map(word).join(' then ')+'.</p>'+['feedback','local','full'].map(chart).join('')+'<details><summary>Raw bits before the query</summary><p style="overflow-wrap:anywhere">'+r.input.join(' ')+'</p></details><p>Tick '+r.t+' · true chance on '+(r.truth*100).toFixed(0)+'% · actual bit '+r.actual+'</p>'+table(['Method','First','Second','Chance on'],Object.entries(names).map(([k,l])=>[l,...w.models[k].blocks[i].path.map(word),(r.forecasts[k]*100).toFixed(2)+'%']));
 $('stats').innerHTML=table(['Method','Early nested','Late nested','Late raw'],Object.entries(names).map(([k,l])=>[l,...[['early','distance'],['late','distance'],['late','error']].map(([s,f])=>(data.reduce((x,t)=>x+t.models[k][s][f],0)/data.length).toFixed(6))]));
}
for(const k of ['trial','item','world'])$(k).onchange=draw;
draw();
