const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed))
const labels={first:'First',second:'Second',average:'Average',shared:'Shared',separate:'Separate',two:'Two'},fmt=x=>x.toFixed(3),desc=k=>k.replace('part','First × ').replace('device','Second × ')
function draw(){
let r=DATA.rows[$('seed').value][$('world').value],s=r[$('h').value],j=+$('sensor').value,i=+$('item').value
$('demo').innerHTML='<p>Sensor '+j+' at tick '+(1039+i)+' · expected future '+fmt(s.expected[i][j])+' · observed '+fmt(s.actual[i][j])+'. Each row of squares marks the selected sensor in gold and its peers in teal.</p><svg viewBox="0 0 560 54" width="100%">'+['part','device'].map((k,b)=>'<text x="0" y="'+(16+26*b)+'">'+['First','Second'][b]+'</text>'+r[k].map((g,n)=>'<rect x="'+(72+10*n)+'" y="'+(3+26*b)+'" width="9" height="16" fill="'+(n===j?'#d89000':g===r[k][j]?'#00776f':'#ddd')+'"/>').join('')).join('')+'</svg>'+table(['Model','Group × retention','Input','Weight','Offset','Forecast'],Object.entries(labels).map(([k,l])=>{let m=s.models[k];return [l,m.names.map(desc).join(', '),m.names.map(n=>fmt(r.features[n][i][j])).join(', '),m.weights[j].map(fmt).join(', '),fmt(m.offset[j]),fmt(m.outputs[i][j])]}))+'<details><summary>Validation errors</summary>'+table(['Candidate','1 tick','16 ticks'],Object.entries(r.scores).map(([k,v])=>[desc(k),...v.map(fmt)]))+'</details>'
}
$('stats').innerHTML=table(['Model','Slow 1','Slow 16','Fast 1','Fast 16'],Object.entries(labels).map(([k,l])=>[l,...['slow','fast'].flatMap(w=>['1','16'].map(h=>['mse','observed'].map(m=>fmt(DATA.rows.reduce((s,r)=>s+r[w][h].models[k][m],0)/20)).join(' / ')))]))
for(let id of ['seed','world','h'])$(id).onchange=draw
for(let id of ['sensor','item']){$(id).value='0';$(id).oninput=draw}draw()
