const el=id=>document.getElementById(id);
function bar(name,v,c){
 return '<div style="margin:12px 0"><div class="row"><span>'+name+'</span><b>'+(100*v).toFixed(2)+'%</b></div><div style="height:12px;background:#e7eeea"><div style="height:100%;width:'+v*100+'%;background:'+c+'"></div></div></div>';
}
function draw(){
 const rel=+el('reliability').value,subset=el('subset').value,step=+el('step').value;
 el('odds').innerHTML=[1,2,3,4].map(i=>bar(i+(i===1?' space':' spaces'),(i<=2?rel:1-rel)/2,i<=2?'#006e6a':'#b84425')).join('');
 const scores=DATA.rows.filter(r=>r.reliability===rel).map(r=>r.history.find(x=>x.step===step)[subset]).filter(Boolean);
 el('heading').textContent='Mean probability error · '+rel*100+'% reliable name';
 el('count').textContent=scores.length+' independent runs contribute to this comparison. Lower is better.';
 el('chart').innerHTML=Object.entries({single:'Choose one light',linear:'Add the clues',pair:'Count pairs',network:'Neural network'}).map(([k,label])=>bar(label,scores.reduce((s,x)=>s+x[k],0)/scores.length,'#006e6a')).join('');
}
for(const id of ['step','subset','reliability'])el(id).onchange=draw;
draw();
