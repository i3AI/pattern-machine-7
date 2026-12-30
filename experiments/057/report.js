const $=id=>document.getElementById(id),rows=DATA.rows,names={events:'On group changes',stride:'Every fourth tick',ticks:'Every tick',skip:'On symbol change',raw:'Raw symbols',first:'First groups',places:'Given places',regions:'Given regions'};
$('trial').innerHTML=rows.map(r=>'<option>'+r.seed+'</option>').join('');$('trial').value='1100';
$('model').innerHTML=Object.entries(names).map(([n,l])=>'<option value="'+n+'">'+l+'</option>').join('');$('model').value='events';
function draw(){
 const w=$('world').value,k=$('step').value,r=rows.find(t=>t.seed==$('trial').value)[w],n=$('model').value,i=$('item').value-1;
 const avg=(m,f)=>rows.reduce((s,t)=>s+f(t[w].stats[m]),0)/rows.length;
 $('stats').innerHTML='<div class="scroll"><table><tr><th>Method</th><th>Groups</th><th>Boundaries</th><th>Distance</th></tr>'+Object.entries(names).map(([j,l])=>'<tr><td>'+l+'</td><td>'+avg(j,t=>t.groups).toFixed(1)+'</td><td>'+Math.round(avg(j,t=>t.events))+'</td><td>'+avg(j,t=>t.scores[k].distance).toFixed(5)+'</td></tr>').join('')+'</table></div>';
 const strip=m=>{const a=r.stream.map(z=>r.stats[m].map[z]);return '<p>'+names[m]+'</p><svg style="width:100%" viewBox="0 0 768 26">'+a.map((v,j)=>'<rect x="'+8*j+'" width="8" height="25" fill="hsl('+(v*137%360+155)%360+',45%,40%)"><title>Tick '+j+' · symbol '+r.stream[j]+' · group '+v+'</title></rect>'+(a[j-1]!=v?'<rect x="'+8*j+'" width="1" height="25" fill="white"/>':'')).join('')+'</svg>'};
 const pred=r.stats[n].scores[k].examples[i],truth=r.truth[i],max=Math.max(...pred,...truth);
 const bars=(v,l)=>'<p>'+l+'</p><svg viewBox="0 0 768 76" style="width:100%">'+v.map((p,j)=>'<rect x="'+16*j+'" y="'+(75-74*p/max)+'" height="'+74*p/max+'" width="14" fill="'+(r.actual[i]==j?'#b84425':'#006e6a')+'"><title>Symbol '+j+' · '+(100*p).toFixed(2)+'%</title></rect>').join('')+'</svg>';
 $('demo').innerHTML=['raw','first',n,'regions'].map(strip).join('')+'<p>Input '+r.examples[i]+' · selected group '+r.stats[n].map[r.examples[i]]+' · actual future symbol '+r.actual[i]+' · chart maximum '+(100*max).toFixed(1)+'%</p>'+bars(pred,'Model forecast')+bars(truth,'True distribution');
}
for(const id of ['trial','item','world','step','model'])$(id).onchange=draw;
draw();
