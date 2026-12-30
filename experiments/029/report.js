const get=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const names={recent:'Predictive',overlap:'Overlap',trueFirst:'True places',longer:'Predictive, full B',both:'Overlap, full B',ideal:'True regions'};
get('trial').innerHTML=rows.map(r=>'<option>'+r.seed+'</option>').join('');
get('trial').value=String(rows[0].seed);
function draw(){
 const r=rows.find(x=>x.seed==get('trial').value),i=get('item').value-1,t=get('task').value,m=r[t],index=r.test[i];
 const pic=n=>'<span style="display:inline-block;text-align:center;margin:5px"><svg style="display:block;width:64px" viewBox="0 0 4 4" aria-label="Picture '+n+'">'+[...r.images[n]].map((x,k)=>'<rect x="'+k%4+'" y="'+Math.floor(k/4)+'" width="1" height="1" fill="'+(x==='1'?'#006e6a':'#e4ece8')+'"/>').join('')+'</svg>'+n+'</span>';
 const dist=v=>v.map((x,k)=>x?k+' ('+pc(x)+')':'').filter(Boolean).join(' · ');
 let s='<table><tr><th>Model</th><th>Accuracy</th><th>Error</th><th>Precision</th><th>Recall</th></tr>',p=pic(index)+'<p>Input '+index+' · actual lamp '+r.actual[i]+'. Expand for probabilities. B on groups uses code numbers. Omitted entries have zero probability.</p>';
 function pair(label,out,truth){return '<details><summary>'+label+'</summary><p>Predicted · '+dist(out)+'</p><p>Actual · '+dist(truth)+'</p></details>'}
 for(const [k,e] of Object.entries(m.examples))p+=pair(({a:'A frequencies',predictiveA:'A with starting counts'})[k]||('B on groups · '+names[k]),e.output[i],e.actual[i]).replace('</summary>',' · input '+e.input[i]+'</summary>');
 for(const [k,l] of Object.entries(names)){
 const a=rows.map(x=>x[t].scores[k]),v=m.scores[k];
 s+='<tr><td>'+l+'</td>'+['acc','error','precision','recall'].map(q=>'<td>'+pc(mean(a.map(x=>x[q])))+'</td>').join('')+'</tr>';
 p+='<details><summary>C · '+l+' · key '+v.keys[i]+' → lamp '+v.output[i].indexOf(Math.max(...v.output[i]))+'</summary>'+dist(v.output[i])+'</details>';
 }
 get('stats').innerHTML=s+'</table>';get('demo').innerHTML=p;
}
for(const id of ['task','trial','item'])get(id).onchange=draw;
draw();
