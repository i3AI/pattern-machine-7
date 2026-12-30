const $=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',names={forecast:'Forecast',history:'Forecast + pictures',noise:'Forecast + unrelated pictures',position:'Position',rescue:'Position + pictures',raw:'Pictures only',direct:'Direct · new',all:'Direct · all'};
for(const [id,v] of [['trial',rows.map(r=>r.seed)],['clip',rows[0].history.map((_,i)=>i+1)]]){
 $(id).innerHTML=v.map(x=>'<option>'+x+'</option>').join('');$(id).value=String(v[0]);
}
function bars(label,q,y){
 return '<p>'+label+' · most likely cell '+q.indexOf(Math.max(...q))+'</p><svg viewBox="0 0 400 42" style="width:100%;max-width:440px">'+q.map((v,i)=>'<rect x="'+(i*50+2)+'" width="46" y="1" height="40" fill="#eef2ef" stroke="'+(i==y?'#b84425':'none')+'"/><rect x="'+(i*50+4)+'" width="42" y="'+(40-38*v)+'" height="'+38*v+'" fill="#006e6a"><title>'+i+' · '+pc(v)+'</title></rect>').join('')+'</svg>';
}
function draw(){
 const k=$('step').value,r=rows.find(t=>t.seed==$('trial').value),i=$('clip').value-1,[a,b]=r.actions[i],words=['continue','reverse'];
 const avg=(n,m)=>pc(rows.reduce((s,t)=>s+t.models[n][k][m],0)/rows.length);
 $('stats').innerHTML='<div class="scroll"><table><tr><th>Input or model</th><th>Final accuracy</th><th>Distance to next forecast</th></tr>'+Object.keys(names).map(n=>'<tr><td>'+names[n]+'</td><td>'+avg(n,'acc')+'</td><td>'+avg(n,'tv')+'</td></tr>').join('')+'</table></div>';
 $('demo').innerHTML='<p>Cell, color twice · '+r.history[i].join(', ')+' · unrelated input '+r.extra[i].join(', ')+'</p><p>Actions · '+words[a]+' then '+words[b]+'. Next cell '+r.next[i]+', final cell '+r.final[i]+'.</p>'+words.map((w,j)=>bars('First network · '+w,r.state[i][j],j==a?r.next[i]:-1)).join('')+bars('Next forecast · '+words[b],r.target[i][b],r.final[i])+Object.keys(names).map(n=>bars(names[n],r.models[n][k].example[i][b],r.final[i])).join('');
}
for(const id of ['trial','clip','step'])$(id).onchange=draw;
draw();
