const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const keys=Object.keys(DATA.rows[0].models),f=x=>x.toFixed(5),fmt=v=>v===32?'␣':v>=33&&v<127&&!['<','>','&'].includes(String.fromCharCode(v))?String.fromCharCode(v):'['+v+']'
options('item',DATA.rows.map(x=>x.first+'–'+(x.first+9)));options('control',['Original','Shuffled']);options('pos',Array.from({length:20},(_,i)=>31+i))
function draw(){
const rows=DATA.rows.map(x=>+$('control').value?x.control:x),r=rows[$('item').value],i=+$('pos').value,n=rows.reduce((s,x)=>s+x.length,0)
const mean=(k,col)=>f(rows.reduce((s,x)=>s+x.length*x.models[k][col],0)/n)
$('demo').innerHTML='<svg viewBox="0 0 800 60" width="100%">'+r.marks.map((v,j)=>'<rect x="'+(40*j+1)+'" y="6" width="37" height="44" fill="'+(v?'#9fdcd1':'#ddd')+'" stroke="'+(i===j?'#122e38':'none')+'"/><text x="'+(40*j+20)+'" y="34" text-anchor="middle" font-size="13">'+fmt(r.history[30+j])+'</text>').join('')+'</svg><p>Raw history '+r.history.slice(27+i,30+i).map(fmt).join(' ')+' · Event history '+r.eventHistory[i].map(fmt).join(' ')+' · Usual '+fmt(r.usual[i])+' · Actual '+fmt(r.history[30+i])+'</p>'+table(['Method','P(event)','Alternative share','P(actual)'],keys.map(k=>{let m=r.models[k];return [k,f(m.gate[i]),r.marks[i]?f(m.q[i]):'—',f(m.p[i])]}))
$('stats').innerHTML=table(['Method','Timing','Identity','Total bits per byte'],keys.map(k=>[k,...['timing','identity','loss'].map(c=>mean(k,c))]))+'<p>Distinct histories including warmup for Short, event and restored predictors · '+r.contexts.join(' / ')+'</p>'+table(['First document',...keys],rows.map(x=>[x.first,...keys.map(k=>f(x.models[k].loss))]))
}
for(let id of ['item','control','pos'])$(id).onchange=draw;draw()
