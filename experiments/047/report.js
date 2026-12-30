const $=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',names={separate:'Separate groups',reference:'One reference',shared:'Shared grouping',raw:'Separate symbols',pool:'Pool everyone',oracle:'True groups'};
for(const [id,v] of [['trial',rows.map(r=>r.seed)],['item',rows[0].demo.map((_,i)=>i+1)]]){
 $(id).innerHTML=v.map(x=>'<option>'+x+'</option>').join('');$(id).value=String(v[0]);
}
function draw(){
 const r=rows.find(t=>t.seed==$('trial').value),w=$('world').value,k=$('step').value,i=$('item').value-1,l=$('lamp').value,[s,a]=r.demo[i],t=r[w],u=t.results[k];
 const avg=(n,m)=>rows.reduce((v,x)=>v+x[w].results[k].models[n][m],0)/rows.length;
 $('stats').innerHTML='<div class="scroll"><table><tr><th>Model</th><th>Usual answer</th><th>Avoidable error</th><th>Reversal</th></tr>'+Object.keys(u.models).map(n=>'<tr><td>'+names[n]+'</td><td>'+pc(avg(n,'acc'))+'</td><td>'+avg(n,'error').toFixed(4)+'</td><td>'+(w=='random'?'—':pc(avg(n,'reversal')))+'</td></tr>').join('')+'</table></div>';
 $('demo').innerHTML='<p>Symbol '+s+' · setting '+a+' · true chance of on '+(t.truth[l][i]?'90%':'10%')+'</p><svg viewBox="0 0 640 44" style="width:100%">'+u.observations[l][i].map((x,j)=>'<rect x="'+(40*j+2)+'" y="2" width="36" height="37" rx="5" fill="'+(t.visible[i][j]?'#c2e5df':'#edf2f0')+'" stroke-width="3" stroke="'+(a==j?'#c94b11':'none')+'"/><text x="'+(40*j+20)+'" y="27" text-anchor="middle">'+(t.visible[i][j]?x:'–')+'</text>').join('')+'</svg>'+Object.entries(u.models).map(([n,m])=>'<p>'+names[n]+' · group '+m.code[l][s]+' · forecast '+pc(m.example[l][i])+'</p>').join('');
}
for(const id of ['trial','item','step','world','lamp'])$(id).onchange=draw;
draw();
