const get=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(1)+'%';
get('trial').innerHTML=rows.map(r=>'<option>'+r.seed+'</option>').join('');
get('trial').value=String(rows[0].seed);
function draw(){
 const w=rows.find(x=>x.seed==get('trial').value).worlds[get('world').value-1],i=2*get('start').value;
 let s='<p>After '+w.d+' ticks a flash adds '+w.v+' places per tick. Chosen delay <strong>'+w.winner+'</strong>. Random delay '+w.random_lag+'.</p>';
 s+='<table><tr><th>Input</th><th>Tick 5 penalty</th><th>No flash</th><th>Flash</th><th>Both</th><th>Mean probability of truth</th></tr>';
 for(const [k,m] of Object.entries(w.transfer)){
 s+='<tr><td>'+(k===w.winner?'✓ ':'')+k+'</td><td>'+(w.select[k]?w.select[k].loss.toFixed(3):'—')+'</td><td>'+pc(m.ordinary)+'</td><td>'+pc(m.flash)+'</td><td>'+pc(m.paired)+'<div style="height:6px;background:#006e6a;width:'+pc(m.paired)+'"></div></td><td>'+pc(m.probability)+'</td></tr>';
 }
 s+='</table><p>Each row below shows input → predicted position (actual position). Expand to see all 12 probabilities, from position 0 to 11. First forecasts and direct input use 1 for flash.</p>';
 for(const [t,models] of [['1–4 · first forecasts',w.lower],['5 · selection',w.select],['9 · transfer',w.transfer],['5 · perfect inputs',w.idealSelect],['9 · comparisons',{ideal:w.idealTransfer,full:w.full}]]){
 s+='<h3>Tick '+t+'</h3>';
 for(const [k,m] of Object.entries(models)){
 const pair=m.examples.slice(i,i+2);
 s+='<details><summary>'+(k==='direct'?'Direct':k==='full'?'Direct, all clips':k==='ideal'?'Perfect, delay '+w.idealWinner:'Delay '+k)+' · '+pair.map(a=>a.input.join(', ')+' → '+a.output.indexOf(Math.max(...a.output))+' ('+a.actual+')').join(' / ')+'</summary>'+pair.map((a,j)=>'<p>'+(j?'Flash':'No flash')+' · '+a.output.map(x=>x.toFixed(3)).join(' ')+'</p>').join('')+'</details>';
 }
 }
 get('demo').innerHTML=s;
}
for(const id of ['trial','world','start'])get(id).onchange=draw;
draw();
