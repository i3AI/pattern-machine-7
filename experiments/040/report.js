const $=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',names={repeat:'Repeated pairs',list:'All sequences',sample:'Eight sequences',private:'Private tags'};
for(const [id,v] of [['trial',rows.map(r=>r.seed)],['item',[1,2,3,4,5,6,7]]]){
 $(id).innerHTML=v.map(x=>'<option>'+x+'</option>').join('');$(id).value=String(v[0]);
}
function draw(){
 const k=$('mode').value,r=rows.find(t=>t.seed==$('trial').value),u=r.runs[k],i=$('item').value-1,x=u.examples[i],num=n=>n<0?'?':n;
 const avg=f=>pc(rows.reduce((a,t)=>a+f(t.runs[k]),0)/rows.length);
 $('stats').innerHTML='<p>Transitions observed '+avg(t=>t.coverage)+' · Correct path endpoints '+avg(t=>t.decisive)+'</p><div class="scroll"><table><tr><th>Method</th><th>Color accuracy</th><th>Splits</th><th>Mergers</th></tr>'+Object.entries(names).map(([n,l])=>'<tr><td>'+l+'</td>'+['acc','split','merge'].map(m=>'<td>'+avg(t=>t.stats[n][m])+'</td>').join('')+'</tr>').join('')+'</table></div>';
 $('demo').innerHTML='<p>Input '+x.path[0]+' · remembered results for buttons 0 and 1 are '+x.observed.map(num).join(', ')+'. Correct results · '+x.first.join(', ')+'.</p><svg viewBox="0 0 720 78" style="width:100%">'+x.path.map((v,j)=>'<rect x="'+(80*j+1)+'" y="27" rx="6" width="70" height="40" fill="'+(v<0?'#b84425':'#006e6a')+'"/><text x="'+(80*j+36)+'" y="53" fill="white" text-anchor="middle">'+num(v)+'</text><text x="'+(80*j+36)+'" y="20" text-anchor="middle">'+(j?x.actions[j-1]:'Start')+'</text>').join('')+'</svg><p>Correct endpoint '+x.truth+' · '+(x.color?'green':'red')+'. Partner '+x.train+' supplied that color.</p>'+Object.entries(names).map(([n,l])=>{const [a,b,q]=u.stats[n].examples[i];return '<p>'+l+' · partner group '+a+' · test group '+b+' · green '+pc(q)+'</p>'}).join('');
}
for(const id of ['trial','item','mode'])$(id).onchange=draw;
draw();
