const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const keys=Object.keys(DATA.rows[0].models),f=x=>x.toFixed(5),fmt=v=>v===32?'␣':v>=33&&v<127&&!['<','>','&'].includes(String.fromCharCode(v))?String.fromCharCode(v):'['+v+']'
options('item',DATA.rows.map(x=>x.first+'–'+(x.first+9)));options('control',['Original','Shuffled']);options('pos',Array.from({length:20},(_,i)=>31+i))
function draw(){
let rows=DATA.rows.map(x=>+$('control').value?x.control:x),r=rows[$('item').value],i=+$('pos').value,n=rows.reduce((s,x)=>s+x.length,0),nm=rows.reduce((s,x)=>s+x.length*x.fraction,0)
$('demo').innerHTML='<svg viewBox="0 0 800 64" width="100%">'+r.marks.map((v,j)=>'<rect x="'+(40*j+1)+'" y="6" width="37" height="44" fill="'+(r.rare[j]?'#ffbf49':v?'#9fdcd1':'#ddd')+'" stroke="'+(i===j?'#122e38':'none')+'"/><text x="'+(40*j+20)+'" y="34" text-anchor="middle" font-size="13">'+fmt(r.history[30+j])+'</text>').join('')+'</svg><p>Previous bytes '+r.history.slice(18+i,30+i).map(fmt).join(' ')+' · actual next '+fmt(r.history[30+i])+'</p>'+table(['Method','Probability of actual byte','Bits'],keys.map(k=>[k,f(r.models[k].p[i]),f(-Math.log2(r.models[k].p[i]))]))
$('stats').innerHTML=table(['Method','Bits per byte','Marked loss','History rows','Upper updates'],keys.map(k=>[k,f(rows.reduce((s,x)=>s+x.models[k].bits,0)/n),f(rows.reduce((s,x)=>s+x.models[k].marked*x.length*x.fraction,0)/nm),r.models[k].rows,r.models[k].updates]))+table(['First document',...keys],rows.map(x=>[x.first,...keys.map(k=>f(x.models[k].loss))]))
}
for(let id of ['item','control','pos'])$(id).onchange=draw;draw()
