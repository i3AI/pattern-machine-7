const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const rows=DATA.rows,K=Object.keys(rows[0].models),sites=Array.from({length:12},(_,i)=>i+1),f=x=>x.toFixed(6)
options('item',rows.map(r=>r.seed));options('model',K)
for(let k of ['x','y']){options(k,sites);$(k).value='5'}
function draw(){
let r=rows[+$('item').value],t=12*(+$('y').value)+(+$('x').value),k=K[+$('model').value],m=r.models[k],max=Math.max(...r.truth[0],...m.pred[0].map(Math.abs))
function field(v,offset,label){return '<g transform="translate('+offset+' 0)"><text x="120" y="16" text-anchor="middle">'+label+'</text>'+v.map((a,i)=>{let x=i%12*20,y=Math.floor(i/12)*20+24;return '<rect x="'+x+'" y="'+y+'" width="19" height="19" fill="'+(a<0?'#1358a1':'#e76917')+'" fill-opacity="'+Math.abs(a)/max+'" stroke="'+(i===t?'black':'none')+'" stroke-width="2"/>'+([52,91].includes(i)?'<circle r="3" cx="'+(x+10)+'" cy="'+(y+10)+'"/>':'')}).join('')+'</g>'}
function line(k,P){let x=P[0][t],z=P[1][t],pick=x>=z;return [k,f(x),f(z),pick?'A':'B',f(Math.max(r.truth[0][t],r.truth[1][t])-r.truth[pick?0:1][t])]}
$('demo').innerHTML='<svg width="100%" viewBox="0 0 540 274">'+field(r.truth[0],10,'Truth')+field(m.pred[0],290,k)+'</svg><p>Peak magnitude '+f(max)+' · A adds one at site 53 and zero elsewhere. Repeat’s active tile sends '+f(r.lower[0].find(v=>v!==0))+'. The six central values are '+r.models.repeat.code[0].map(f).join(', ')+'.</p>'+table(['Predictor','A','B','Pick','Lost warmth'],[line('Truth',r.truth),...K.map(k=>line(k,r.models[k].pred))])
}
$('stats').innerHTML=table(['Method','Relative error','Regret','Moments','Solve'],K.map(k=>[k,...['err','regret'].map(c=>f(rows.reduce((s,r)=>s+r.models[k][c],0)/rows.length)),...['moments','solve'].map(c=>rows[0].models[k][c]||'Given')]))
for(let id of ['item','x','y','model'])$(id).onchange=draw;draw()
