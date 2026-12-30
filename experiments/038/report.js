const $=id=>document.getElementById(id),rows=DATA.rows,bin=x=>x.toString(2).padStart(4,'0');
for(const [id,v] of [['trial',rows.map(r=>r.seed)],['lamp',rows[0].symbol.map((_,i)=>bin(i))]]){
 $(id).innerHTML=v.map(x=>'<option>'+x+'</option>').join('');$(id).value=String(v[0]);
}
function draw(){
 const r=rows.find(x=>x.seed==$('trial').value),p=parseInt($('lamp').value,2),k=$('step').value;
 const next=[0,1].map(a=>r.symbol[(p*2+a)%16]),end=[0,1,2,3].map(a=>r.symbol[(p*4+a)%16]);
 const list={'First network':r.first,'Second network':r.models.repeat[k],'First twice':r.compose,'Damaged input':r.models.damaged[k],'Direct · new':r.models.direct[k],'Direct · all':r.models.all[k]};
 $('demo').innerHTML='<p>Input symbol '+r.symbol[p]+'. Correct answers for 0 and 1 are '+next.join(', ')+'. For 00, 01, 10 and 11 they are '+end.join(', ')+'.</p><p>Second network input · '+r.first.code[p].join(', ')+'. Damaged input · '+r.first.code[p&13].join(', ')+'.</p>'+Object.entries(list).map(([label,m])=>'<p><strong>'+label+'</strong> · outputs '+m.code[p].join(', ')+' · '+m.count+' groups · '+(m.acc*100).toFixed(2)+'% correct across this world</p><svg style="width:100%" viewBox="0 0 640 39">'+m.code.map((q,j)=>{const hit=String(q)==String(m.code[p]);return '<rect x="'+(40*j+2)+'" y="2" width="36" height="35" rx="5" fill="'+(hit?'#006e6a':'#edf2f0')+'" stroke="'+(p==j?'#c94b11':'none')+'" stroke-width="3"/><text x="'+(40*j+20)+'" y="25" text-anchor="middle" fill="'+(hit?'white':'#123')+'">'+r.symbol[j]+'</text>'}).join('')+'</svg>').join('');
}
for(const id of ['trial','lamp','step'])$(id).onchange=draw;
draw();
