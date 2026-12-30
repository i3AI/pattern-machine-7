const $=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',names={small:'Compressed',large:'All lights',selected:'Selected'};
$('trial').innerHTML=rows.map(r=>'<option>'+r.seed+'</option>').join('');$('trial').value='860';
function draw(){
 const r=rows.find(t=>t.seed==$('trial').value),w=$('world').value,k=$('step').value,i=$('item').value-1,x=r.rows[i],d=r[w].detail[i],u=r[w].results[k];
 const avg=(n,m)=>(rows.reduce((a,t)=>a+t[w].results[k][n][m],0)/rows.length).toFixed(4);
 $('stats').innerHTML='<div class="scroll"><table><tr><th>Model</th><th>Validation</th><th>Test</th><th>Avoidable</th><th>Exception accuracy</th></tr>'+Object.entries(names).map(([n,l])=>'<tr><td>'+l+'</td>'+['valid','error','excess'].map(m=>'<td>'+avg(n,m)+'</td>').join('')+'<td>'+pc(avg(n,'flips'))+'</td></tr>').join('')+'</table></div>';
 $('demo').innerHTML='<p>Button '+(x>>3)+' · usual answer '+r.base[i]+' · actual '+r.actual[i]+'. '+(w=='clue'?'Right lights triggering a flip · '+r.trigger.toString(2).padStart(3,'0'):'The right lights have no effect.')+'</p><svg viewBox="0 0 450 68" style="width:100%;max-width:450px">'+[2,1,0].map((j,h)=>'<rect x="'+(h*150+4)+'" y="2" width="136" height="64" rx="10" fill="#e5ece8"/>'+[x,d].map((v,b)=>'<circle cx="'+(150*h+44+54*b)+'" cy="34" r="19" fill="'+((v>>j)&1?'#006e6a':'white')+'"/>').join('')).join('')+'</svg><p>Chance given all evidence '+pc(r[w].truth[i])+' · '+(u.accept?'keep compressed':'restore all lights')+'.</p><svg viewBox="0 0 510 110" style="width:100%">'+Object.entries(names).map(([n,l],j)=>{const q=u[n].examples[i];return '<text y="'+(24+35*j)+'">'+l+'</text><rect x="145" y="'+(8+35*j)+'" width="'+270*q+'" height="18" fill="#006e6a"/><text x="430" y="'+(24+35*j)+'">'+pc(q)+'</text>'}).join('')+'</svg>';
}
for(const id of ['trial','item','step','world'])$(id).onchange=draw;
draw();
