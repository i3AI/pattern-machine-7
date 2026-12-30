const $=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',names={'1':'One round','7':'Seven rounds','8':'Eight rounds',reach:'Reachable displays',list:'All sequences',path:'One route'};
for(const [id,v] of [['trial',rows.map(r=>r.seed)],['item',rows[0].examples.map((_,i)=>i+1)]]){
 $(id).innerHTML=v.map(x=>'<option>'+x+'</option>').join('');$(id).value=String(v[0]);
}
function draw(){
 const r=rows.find(t=>t.seed==$('trial').value),i=$('item').value-1,x=r.examples[i],k=$('task').value;
 $('demo').innerHTML='<p>Test input '+x.trace[0][1]+' · observed next symbols for buttons 0 and 1 are '+x.first.join(', ')+'. Blank is '+r.blank+'.</p><svg viewBox="0 0 720 118" style="width:100%">'+x.trace.map((pair,j)=>'<text x="'+(80*j+36)+'" y="20" text-anchor="middle">'+(j?x.actions[j-1]:'Start')+'</text>'+pair.map((v,b)=>'<rect x="'+(80*j+1)+'" y="'+(28+b*45)+'" width="71" height="40" rx="6" fill="'+(j===8?'#006e6a':b?'#b84425':'#173744')+'"/><text x="'+(80*j+36)+'" y="'+(53+45*b)+'" fill="white" text-anchor="middle">'+v+'</text>').join('')).join('')+'</svg><p>Both partners · '+(x.color?'green':'red')+' · reward '+x.reward+'. Correct answer for the selected question · '+x[k]+'.</p><div class="scroll"><table><tr><th>Method</th><th>Partner group</th><th>Test group</th><th>Chance of 1</th><th>World accuracy</th></tr>'+Object.entries(names).map(([n,l])=>{const m=r.stats[n],v=m[k];return '<tr><td>'+l+'</td><td>'+m.keys[i].join('</td><td>')+'</td><td>'+pc(v.demo[i])+'</td><td>'+pc(v.acc)+'</td></tr>'}).join('')+'</table></div>';
}
for(const id of ['trial','item','task'])$(id).onchange=draw;
draw();
