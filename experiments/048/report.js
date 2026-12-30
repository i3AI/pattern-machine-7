const $=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',names={repeat:'Group twice',reference:'Reference twice',pool:'Pool by pair',raw:'Raw symbol',flat:'Four neighbors',oracle:'True pairs'};
for(const [id,v] of [['trial',rows.map(r=>r.seed)],['item',rows[0].examples.map((_,i)=>i+1)]]){
 $(id).innerHTML=v.map(x=>'<option>'+x+'</option>').join('');$(id).value=String(v[0]);
}
function draw(){
 const r=rows.find(t=>t.seed==$('trial').value),w=$('world').value,k=$('step').value,i=$('item').value-1,[s,a]=r.examples[i],t=r[w],u=t.results[k];
 const avg=(n,m)=>rows.reduce((v,x)=>v+x[w].results[k][n][m],0)/rows.length;
 $('stats').innerHTML='<div class="scroll"><table><tr><th>Model</th><th>Seen</th><th>Missing</th><th>Missing error</th></tr>'+Object.keys(u).map(n=>'<tr><td>'+names[n]+'</td><td>'+pc(avg(n,'seen'))+'</td><td>'+pc(avg(n,'missing'))+'</td><td>'+avg(n,'gap').toFixed(4)+'</td></tr>').join('')+'</table></div>';
 const src=r.source,H=src.hidden,pair=2*H[0][s]+H[1][s];
 $('demo').innerHTML='<p>Symbol '+s+' · true pair '+pair+' · setting '+a+' · true chance of C on '+(t.truth[i]?'90%':'10%')+'</p><svg viewBox="0 0 680 152" style="width:100%">'+r.mask.map((line,h)=>'<text x="7" y="'+(h*38+25)+'">'+h+'</text>'+line.map((x,j)=>'<rect x="'+(40*j+38)+'" y="'+(38*h+2)+'" width="36" height="33" rx="5" fill="'+(x?'#006e6a':'#edf2f0')+'" stroke-width="3" stroke="'+(a==j?'#c94b11':'none')+'"/>').join('')).join('')+'</svg>'+['separate','reference'].map(n=>'<p>First groups · '+names[n=='separate'?'repeat':n]+' · '+src.structured.results[k].models[n].code.map(c=>c[s]).join(', ')+'</p>').join('')+Object.entries(u).map(([n,m])=>'<p>'+names[n]+(m.code.length?' · code '+m.code[s]:'')+' · C forecast '+pc(m.examples[i])+'</p>').join('');
 const e=src.structured.results[k].models, [id,j]=src.demo[i];
 $('demo').innerHTML+='<p>Earlier training example · symbol '+id+', setting '+j+'. True chances for A and B · '+src.structured.truth.map(q=>q[i]?'90%':'10%').join(', ')+'.</p>'+['separate','reference'].map(n=>'<p>'+names[n=='separate'?'repeat':n]+' · '+e[n].example.map(q=>pc(q[i])).join(', ')+'</p>').join('');
}
for(const id of ['trial','item','step','world'])$(id).onchange=draw;
draw();
