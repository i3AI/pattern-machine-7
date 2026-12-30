const get=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const names={carry:'Move counts',drop:'Delete counts',revise:'Rebuild',flat:'Flat',first:'First only',recent:'Recent only',delayed:'Delayed merge',ideal:'True regions'};
get('step').innerHTML=Array.from({length:48},(_,j)=>'<option value="'+j+'">'+(j+1)+'</option>').join('');
get('step').value='24';
get('trial').innerHTML=rows.slice(0,3).map(r=>'<option>'+r.seed+'</option>').join('');
get('trial').value=String(rows[0].seed);
function draw(){
 const r=rows.find(x=>x.seed==get('trial').value),i=get('item').value-1,j=get('step').value,t=get('task').value,m=r[t].rounds[j],index=r.test[i];
 const pic=n=>'<span style="display:inline-block;text-align:center;margin:5px"><svg style="display:block;width:64px" viewBox="0 0 4 4" aria-label="Picture '+n+'">'+[...r.images[n]].map((x,k)=>'<rect x="'+k%4+'" y="'+Math.floor(k/4)+'" width="1" height="1" fill="'+(x==='1'?'#006e6a':'#e4ece8')+'"/>').join('')+'</svg>'+n+'</span>';
 const dist=v=>v.map((x,k)=>x?k+' ('+pc(x)+')':'').filter(Boolean).join(' · ');
 let s='<table><tr><th>Model</th><th>Accuracy</th><th>Error</th><th>Precision</th><th>Recall</th></tr>',p=pic(index)+'<p>Picture '+index+' · actual lamp '+m.actual[i]+'. Predictions below use picture or code numbers and omit zeros. Empty forecasts indicate no data.</p>';
 let chart='<svg viewBox="0 0 600 210" style="width:100%" role="img" aria-label="Accuracy over 48 rounds"><path d="M35 10V180H585M310 10V180" fill="none" stroke="#aaa"/><text y="18" font-size="11">100%</text><text y="180" font-size="11">0%</text><text x="35" y="200">1</text><text x="310" y="200">25</text><text x="565" y="200">48</text>';
 for(const [k,color] of Object.entries({carry:'#af4528',delayed:'#7355bb',recent:'#006e6a'})){
 const line=r[t].rounds.map((_,u)=>(35+u*550/47)+','+(180-170*mean(rows.map(z=>z[t].rounds[u].scores[k].acc)))).join(' ');
 chart+='<polyline fill="none" stroke="'+color+'" stroke-width="2.5" points="'+line+'"/>';
 }
 get('curve').innerHTML=chart+'</svg><p>Mean accuracy by round · <b style="color:#006e6a">Recent only</b> · <b style="color:#7355bb">Delayed merge</b> · <b style="color:#af4528">Immediate merge</b>. The vertical line marks the midpoint.</p>';
 function pair(label,out,truth){return '<details><summary>'+label+'</summary><p>Predicted · '+dist(out)+'</p><p>Actual · '+dist(truth)+'</p></details>'}
 p+='<p>B table entries · '+m.cells+'. Deletion keeps '+pc(m.retained)+' of the historical weight retained by moving counts before new examples.</p>';
 p+=pair('Recent from code '+m.scores.first.keys[i],m.recent[i],m.upperTrue[i])+pair('Delayed from code '+m.scores.first.keys[i],m.delayed[i],m.upperTrue[i]);
 p+=pair('Moved B counts from code '+m.scores.first.keys[i],m.carry[i],m.upperTrue[i])+pair('Deleted B counts from code '+m.scores.first.keys[i],m.drop[i],m.upperTrue[i])+pair('A from picture '+index,m.a[i],m.atrue[i])+pair('B from picture '+index,m.b[i],m.btrue[i])+pair('B from code '+m.scores.first.keys[i],m.upper[i],m.upperTrue[i])+pair('B then A from picture '+index,m.flat[i],m.flatTrue[i]);
 for(const [k,l] of Object.entries(names)){
 const a=rows.map(x=>x[t].rounds[j].scores[k]),v=m.scores[k];
 s+='<tr><td>'+l+'</td>'+['acc','error','precision','recall'].map(q=>'<td>'+pc(mean(a.map(x=>x[q])))+'</td>').join('')+'</tr>';
 p+='<details><summary>C · '+l+' · group '+v.keys[i]+' → lamp '+v.output[i].indexOf(Math.max(...v.output[i]))+'</summary>'+dist(v.output[i])+'</details>';
 }
 get('stats').innerHTML=s+'</table>';get('demo').innerHTML=p;
}
for(const id of ['task','trial','step','item'])get(id).onchange=draw;
draw();
