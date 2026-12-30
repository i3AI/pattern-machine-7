const get=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const names={twoX:'Group X then Y',twoY:'Group Y then X',flatX:'Sequence X then Y',flatY:'Sequence Y then X',X:'X alone',Y:'Y alone',pool:'Pool all'};
get('trial').innerHTML=rows.map(r=>'<option>'+r.seed+'</option>').join('');
get('trial').value=String(rows[0].seed);
function draw(){
 const r=rows.find(x=>x.seed==get('trial').value),i=get('item').value-1,j=get('step').value,m=r.history[j],index=r.test[i];
 const pic=n=>'<span style="display:inline-block;text-align:center;margin:5px"><svg style="display:block;width:64px" viewBox="0 0 4 4" aria-label="Picture '+n+'">'+[...r.images[n]].map((x,k)=>'<rect x="'+k%4+'" y="'+Math.floor(k/4)+'" width="1" height="1" fill="'+(x==='1'?'#006e6a':'#e4ece8')+'"/>').join('')+'</svg>'+n+'</span>';
 const dist=v=>v.map((x,k)=>x?k+' ('+pc(x)+')':'').filter(Boolean).join(' · ');
 let s='<p>Best training score · '+m.ties.map(k=>names[k]).join(' and ')+'. Informed order · '+names[r.informed]+'.</p><table><tr><th>Proposal</th><th>Penalty</th><th>Run error</th><th>Mean error</th></tr>',p=pic(index)+'<p>Input picture '+index+'. Expand for probabilities by picture number. The second grouping uses code numbers. Zero probabilities are omitted.</p>';
 function pair(label,out,truth){return '<details><summary>'+label+'</summary><p>Predicted · '+dist(out)+'</p><p>Actual · '+dist(truth)+'</p></details>'}
 for(const [k,e] of Object.entries(r.examples))p+=pair(names[k]+' · input '+e.input[i],e.output[i],e.actual[i]);
 p+='<h3>Predictions for C</h3>';
 for(const [k,l] of Object.entries(names)){
 const a=rows.map(x=>x.history[j].scores[k]),e=mean(a.map(x=>x.error)),v=m.scores[k];
 s+='<tr><td>'+l+'</td><td>'+v.loss.toFixed(3)+'</td><td>'+pc(v.error)+'</td><td>'+pc(e)+'<div style="height:6px;background:#b84425;width:'+pc(e)+'"></div></td></tr>';
 p+=pair(l+' · key '+v.keys[i],v.output[i],r.actual[i]);
 }
 get('stats').innerHTML=s+'</table>';get('demo').innerHTML=p;
}
for(const id of ['trial','step','item'])get(id).onchange=draw;
draw();
