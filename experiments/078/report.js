const $=id=>document.getElementById(id),rows=DATA.rows;
const names={search:'Row prediction',scene:'Scene prediction',subset:'24 candidates',given:'Given encounter',current:'Current only',previous:'Previous scene'};
function options(id,items){$(id).innerHTML=items.map((r,i)=>'<option value="'+i+'">'+r+'</option>').join('');$(id).value='0'}
options('trial',rows.map(r=>r.seed));options('model',Object.values(names));
function draw(){
 const data=rows.map(r=>r[$('world').value][$('delay').value]),w=data[$('trial').value],i=+$('item').value,r=w.examples[i],k=Object.keys(names)[$('model').value],m=w.runs[$('size').value].models[k],t=+$('tick').value;
 const table=(head,lines)=>'<div class="scroll"><table><tr>'+head.map(k=>'<th>'+k+'</th>').join('')+'</tr>'+lines.map(a=>'<tr>'+a.map(k=>'<td>'+k+'</td>').join('')+'</tr>').join('')+'</table></div>';
 const x=j=>15+738*(j+.5)/w.width,level=v=>[94,42,146][v];
 const strip='<svg style="width:100%" viewBox="0 0 768 194"><path d="M15 94H753" stroke="#96a4af" stroke-width="2"/>'+[r.green,r.blue].map((v,h)=>'<rect x="'+(x(v)-6)+'" y="26" width="12" height="136" rx="4" fill="'+(h?'#3670bf':'#208453')+'"/>').join('')+'<circle cx="'+x(r.dot[t])+'" cy="94" r="8" fill="'+(r.bright[t]?'#ffb11a':'#68452d')+'" stroke="#152f39" stroke-width="2"/>'+m.examples[i][t].map((v,h)=>'<circle cx="'+x((r.dot[t]+1)%w.width)+'" cy="'+level(h)+'" r="'+(2+12*Math.sqrt(v))+'" fill="#c9562b" opacity=".5"/>').join('')+'<circle cx="'+x((r.dot[t]+1)%w.width)+'" cy="'+level(r.actual[t])+'" r="16" stroke="#162831" stroke-width="2" fill="none"/></svg>';
 const trace=m.gates[i];const plot='<svg style="width:100%" viewBox="0 0 768 104">'+r.dot.map((v,h)=>v==r.green||v==r.blue?'<rect x="'+(h*768/r.dot.length)+'" width="4" height="104" fill="'+(v==r.green?'#208453':'#3670bf')+'" opacity=".45"/>':'').join('')+'<polyline stroke="#a84324" fill="none" stroke-width="2" points="'+trace.map((v,h)=>h*768/trace.length+','+(100-v*96)).join(' ')+'"/><path d="M'+t*768/trace.length+' 0v104" stroke="black"/></svg>';
 $('demo').innerHTML=strip+'<p>Scene '+r.ids[t]+' · tick '+t+' · dot '+(r.bright[t]?'bright':'dim')+' · actual next row '+['center','up','down'][r.actual[t]]+'</p>'+plot+'<p>Memory write at this tick '+(trace[t]*100).toFixed(1)+'%</p>'+table(['Forecast','Center','Up','Down'],Object.entries(names).map(([key,l])=>[l,...w.runs[$('size').value].models[key].examples[i][t].map(v=>(v*100).toFixed(2)+'%')]));
 $('stats').innerHTML=table(['Method','Paired','Direction','Correct mass','False turns','At green','Elsewhere'],Object.entries(names).map(([key,l])=>[l,...['paired','direction','mass','false','write','other'].map(f=>(data.reduce((s,u)=>s+u.runs[$('size').value].models[key][f],0)*100/data.length).toFixed(2)+'%')]));
}
function reset(){
 const r=rows[$('trial').value][$('world').value][$('delay').value].examples[$('item').value];
 $('tick').max=r.dot.length-1;$('tick').value=r.dot.indexOf(r.blue);draw();
}
for(const k of ['trial','size','delay','item','world'])$(k).onchange=reset;
$('tick').oninput=draw;$('model').onchange=draw;reset();
