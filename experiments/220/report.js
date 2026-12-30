const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const keys=Object.keys(DATA.rows[0].models),f=x=>x.toFixed(4)
options('seed',DATA.rows.map(r=>r.seed));options('method',keys);$('method').value='0'
function seed(){let r=DATA.rows[$('seed').value];options('item',r.ids.map((t,i)=>(t+1)+(r.truth[i]?' · change':' · before')));$('item').value='1';draw()}
function draw(){
let r=DATA.rows[$('seed').value],i=+$('item').value,m=r.models[keys[$('method').value]],z=r.symbols[i],p=m.forecast[i],q=m.upper[i]
$('demo').innerHTML='<svg viewBox="0 0 720 265" width="100%">'+r.hist[i].map((x,j)=>'<rect x="'+30*j+'" width="29" height="33" fill="hsl('+60*r.mode[x]+',50%,78%)"/><text x="'+(30*j+15)+'" y="22" font-size="13" text-anchor="middle">'+x+'</text>').join('')+p.map((v,j)=>'<rect x="'+(4*j+0.25)+'" y="'+(205-v*150)+'" width="3.5" height="'+(150*v)+'" fill="'+(j===z?'#df951f':'#00776f')+'"/><text x="'+(4*j+2)+'" y="'+(223+11*(j%4))+'" font-size="7" text-anchor="middle">'+j+'</text>').join('')+'</svg><p>Observed '+z+' · group '+m.codes[i]+' · forecast '+f(p[z])+(m.updates?' · event probability '+f(m.hazard[i])+' · marked after observation '+(m.emit[i]?'yes':'no'):'')+'</p>'+table(['Model','Predicted symbol','Probability of actual'],keys.map(k=>{let a=r.models[k].forecast[i];return [k,a.indexOf(Math.max(...a)),f(a[z])]}))+(m.updates?'<details><summary>Upper forecast before combining</summary>'+table(['Symbol','Probability'],q.map((v,n)=>[n,f(v)]))+'</details>':'')
}
$('stats').innerHTML=table(['Method','Readings','Entry groups','Loss','Region loss','Accuracy','History rows'],keys.map(k=>[k,...['n','groups','loss','atChange','accuracy','rows'].map(x=>f(DATA.rows.reduce((s,r)=>s+r.models[k][x],0)/20))]))
$('events').innerHTML=table(['Method','Mode precision','Mode recall','Region precision','Region recall'],['repeat','once','firstGiven','given'].map(k=>[k,...['modeStats','regionStats'].flatMap(x=>[0,1].map(h=>f(DATA.rows.reduce((s,r)=>s+r.models[k][x][h],0)/20)))]))
$('seed').onchange=seed;$('method').onchange=draw;$('item').onchange=draw;seed()
