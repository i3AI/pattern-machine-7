const $=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',names={contrast:'Button contrast',passive:'Unpressed grouping',marginal:'Overall contrast',oracle:'True groups',raw:'Pooled counts',uniform:'Uniform'};
$('trial').innerHTML=rows.map(r=>'<option>'+r.seed+'</option>').join('');$('trial').value='1080';
function strip(l,v){
 const max=Math.max(.07,...v);
 return '<p>'+l+'</p><svg viewBox="0 0 640 46" style="width:100%">'+v.map((p,j)=>'<rect x="'+20*j+'" width="18" height="45" fill="#e7eeea"/><rect x="'+20*j+'" y="'+(45-44*p/max)+'" width="18" height="'+44*p/max+'" fill="#006e6a"><title>'+j+' · '+pc(p)+'</title></rect>').join('')+'</svg><small>Scale 0 to '+pc(max)+'</small>';
}
function draw(){
 const w=$('world').value,r=rows.find(t=>t.seed==$('trial').value),t=r[w],i=$('item').value-1,s=r.start[i],avg=(n,k)=>rows.reduce((a,u)=>a+u[w].models[n][k],0)/rows.length;
 $('stats').innerHTML='<div class="scroll"><table><tr><th>Method</th><th>Distance</th><th>Mass on correct group</th><th>Label transfer</th></tr>'+Object.entries(names).map(([n,l])=>'<tr><td>'+l+'</td><td>'+avg(n,'distance').toFixed(5)+'</td><td>'+pc(avg(n,'mass'))+'</td><td>'+(t.models[n].code?pc(avg(n,'transfer')):'—')+'</td></tr>').join('')+'</table></div>';
 $('demo').innerHTML='<p>Unpressed symbol '+s+'. For the separate labeling test · '+r.given.map(j=>j+' → '+r.labels[j]).join(', ')+'. Label of '+s+' is '+r.labels[s]+'.</p>'+strip('True distribution after a press',t.truth[i])+Object.entries(t.models).map(([n,m])=>strip(names[n]+(m.code?' · group '+m.code[s]+' · label forecast '+m.label[s]:''),m.examples[i])).join('');
}
for(const id of ['trial','item','world'])$(id).onchange=draw;
draw();
