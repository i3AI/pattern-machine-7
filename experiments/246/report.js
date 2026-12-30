const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const rows=DATA.rows,K=Object.keys(rows[0].models),f=x=>x.toFixed(5)
options('item',rows.map(r=>r.seed));options('pos',Array.from({length:16},(_,i)=>i+1))
function draw(){
let r=rows[+$('item').value],i=+$('pos').value,x=r.inputs[i],o=r.older[x>>4],v=x%16
$('demo').innerHTML='<p>History '+x.toString(2).padStart(8,'0')+' · Next '+r.truth[i][0]+' · Fourth '+r.truth[i][1]+'</p><svg width="100%" viewBox="0 0 600 86">'+r.recent.map((a,j)=>'<rect x="'+(j*150+4)+'" width="142" y="3" height="78" rx="6" fill="'+(o===j?'#ffd277':'#b3e4db')+'"/><text x="'+(j*150+75)+'" text-anchor="middle" y="32">Older '+j+'</text><text x="'+(j*150+75)+'" text-anchor="middle" y="60">Send '+a[v]+'</text>').join('')+'</svg>'+table(['Model','Code','Next','Fourth'],K.map(k=>[k,r.models[k].state[i],...r.models[k].prob[i].map(f)]))
}
$('stats').innerHTML=table(['Model','Next','Fourth','Population next','Population fourth'],K.map(k=>[k,...['bits','population'].flatMap(c=>[0,1].map(j=>f(rows.reduce((s,r)=>s+r.models[k][c][j],0)/rows.length)))]))+'<p>Mean independent limit for next reading · '+f(rows.reduce((s,r)=>s+r.bound,0)/rows.length)+' bits.</p>'
for(let id of ['item','pos'])$(id).onchange=draw;draw()
