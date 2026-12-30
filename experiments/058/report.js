const $=id=>document.getElementById(id),rows=DATA.rows,names={events:'On changes',first:'First groups',measured:'Average duration',1:'Every tick',2:'Every 2',4:'Every 4',8:'Every 8',12:'Every 12',16:'Every 16',raw:'Raw powers',long:'Direct at 16',places:'Given places',regions:'Given regions',pooled:'Ignore current symbol',uniform:'Uniform'};
$('trial').innerHTML=rows.map(r=>'<option>'+r.seed+'</option>').join('');$('trial').value=String(rows[0].seed);
$('model').innerHTML=Object.entries(names).map(([n,l])=>'<option value="'+n+'">'+l+'</option>').join('');$('model').value='events';
function draw(){
 const w=$('rate').value,k=$('cut').value,n=$('model').value,i=$('item').value-1;
 const data=t=>{const x=t.rates[w];return {...x,stats:{...x.common,...x.cuts[k].models}}};
 const r=data(rows.find(t=>t.seed==$('trial').value));
 const avg=(m,f)=>rows.reduce((s,t)=>s+f(data(t).stats[m]),0)/rows.length;
 $('stats').innerHTML='<div class="scroll"><table><tr><th>Method</th><th>Mean groups</th><th>Exact runs</th><th>Distance</th></tr>'+Object.entries(names).map(([j,l])=>'<tr><td>'+l+'</td><td>'+avg(j,t=>t.groups).toFixed(1)+'</td><td>'+Math.round(avg(j,t=>t.matches)*20)+'</td><td>'+avg(j,t=>t.distance).toFixed(5)+'</td></tr>').join('')+'</table></div>';
 const strip=m=>{const a=r.stream.map(z=>r.stats[m].map[z]);return '<p>'+names[m]+'</p><svg style="width:100%" viewBox="0 0 768 26">'+a.map((v,j)=>'<rect x="'+8*j+'" width="8" height="25" fill="hsl('+(v*137%360+155)%360+',45%,40%)"><title>Tick '+j+' · symbol '+r.stream[j]+' · group '+v+'</title></rect>'+(a[j-1]!=v?'<rect x="'+8*j+'" width="1" height="25" fill="white"/>':'')).join('')+'</svg>'};
 const pred=r.stats[n].examples[i],truth=r.truth[i],max=Math.max(...pred,...truth);
 const bars=(v,l)=>'<p>'+l+'</p><svg viewBox="0 0 768 76" style="width:100%">'+v.map((p,j)=>'<rect x="'+16*j+'" y="'+(75-74*p/max)+'" height="'+74*p/max+'" width="14" fill="'+(r.actual[i]==j?'#b84425':'#006e6a')+'"><title>Symbol '+j+' · '+(100*p).toFixed(2)+'%</title></rect>').join('')+'</svg>';
 $('demo').innerHTML=['raw','first',n,'regions'].map(strip).join('')+'<p>Input '+r.input[i]+' · selected group '+r.stats[n].map[r.input[i]]+' · actual future symbol '+r.actual[i]+' · chart maximum '+(100*max).toFixed(1)+'%</p>'+bars(pred,'Model forecast')+bars(truth,'True distribution');
}
for(const id of ['trial','item','rate','cut','model'])$(id).onchange=draw;
draw();
