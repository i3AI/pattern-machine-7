const $=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(1)+'%',names={adaptive:'Adaptive',two:'Groups of four',one:'Pairs',symbol:'Separate symbols',equal:'Equal weights',noTwo:'Without groups of four',noRaw:'Without separate symbols',oracle:'Correct rule supplied',compose:'Adaptive · first twice',direct:'Adaptive · direct'};
for(const [id,v] of [['trial',rows.map(r=>r.seed)],['item',[1,2,3,4,5,6,7,8]]]){
 $(id).innerHTML=v.map(x=>'<option>'+x+'</option>').join('');$(id).value=String(v[0]);
}
function draw(){
 const k=$('level').value,r=rows.find(t=>t.seed==$('trial').value),u=r.source,t=r.tasks[k],j=$('task').value-1,i=$('item').value-1,p=t.order[j][8+i],s=u.symbol;
 $('scores').innerHTML='<div class="scroll"><table><tr><th>Rule</th><th>Average squared error</th><th>Selected case · chance of a point</th></tr>'+Object.entries(names).map(([n,label])=>'<tr><td>'+label+'</td><td>'+(rows.reduce((a,x)=>a+x.tasks[k].scores[n].error,0)/rows.length).toFixed(4)+'</td><td>'+pc(t.scores[n].demo[j][i])+'</td></tr>').join('')+'</table></div>';
 const first=u.first.code,ans=[0,1,2,3].map(a=>s[(4*p+a)%16]);
 $('demo').innerHTML='<p>Observed symbol → reward · '+t.order[j].slice(0,8).map((q,b)=>s[q]+' → '+t.labels[j][b]).join(' &nbsp; ')+'</p><p>Test symbol '+s[p]+' · actual reward '+t.labels[j][8+i]+' · adaptive forecast '+pc(t.scores.adaptive.demo[j][i])+'</p><svg viewBox="0 0 480 105" style="width:100%">'+t.weights[j].map((w,h)=>'<text x="0" y="'+(22+h*34)+'">'+['Groups of four','Pairs','Symbols'][h]+'</text><rect x="145" y="'+(7+34*h)+'" height="18" width="'+260*w+'" fill="#006e6a"/><text x="416" y="'+(22+34*h)+'">'+pc(w)+'</text>').join('')+'</svg><p>Weights after eight examples. The first network receives symbol '+s[p]+' and predicts '+first[p].join(', ')+' for actions 0 and 1. Correct symbols · '+[0,1].map(a=>s[(2*p+a)%16]).join(', ')+'.</p><p>The second network receives that pair. The damaged version receives '+first[p&13].join(', ')+'. Direct networks receive symbol '+s[p]+'. Correct outputs for actions 00, 01, 10, 11 · '+ans.join(', ')+'.</p>'+Object.entries({repeat:'Second network',damaged:'Damaged',direct:'Direct · second block',all:'Direct · all clips'}).map(([n,l])=>'<p>'+l+' · '+u.models[n][1].code[p].join(', ')+'</p>').join('');
}
for(const id of ['trial','item','task','level'])$(id).onchange=draw;
draw();
