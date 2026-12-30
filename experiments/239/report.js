const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const rows=DATA.rows,f=x=>x.toFixed(4),binary=v=>v.toString(2).padStart(4,'0')
options('traffic',['48 cars','72 cars']);options('budget',[2,4,5,8,16]);$('budget').value='3'
options('item',rows.map(r=>r.seed));options('pos',Array.from({length:7},(_,i)=>i+1))
function draw(){
let batch=rows.map(row=>+$('traffic').value?row.shift:row.same),b=[2,4,5,8,16][+$('budget').value],K=['count','detail','present'+b,'future'+b,'context'+b],r=batch[+$('item').value],i=+$('pos').value,frames=r.frames[i].concat([r.frames[i+1][0]])
$('demo').innerHTML='<svg width="100%" viewBox="0 0 648 208"><rect x="240" y="2" width="200" height="200" fill="#ffeed0"/>'+frames.map((a,h)=>'<text x="12" y="'+(27+h*40)+'">'+h+'</text>'+a.map((v,j)=>'<rect x="'+(44+50*j)+'" y="'+(9+h*40)+'" width="42" height="26" rx="7" fill="'+(v?'#007b71':'#d6dee0')+'"/>').join('')).join('')+'<path d="M440 0 V205" stroke="#ef8229" stroke-width="4"/></svg><p>Initial patterns · '+r.inputs[i].map(binary).join(' / ')+' · Budget '+b+'</p>'+table(['Method','Codes left / middle / right','Crossings','Cars left'],[['Observed','—',r.flow[i],r.number[i]],...K.map(k=>{let m=r.models[k];return [k,m.mapping?r.inputs[i].map(v=>m.mapping[v]).join(' / '):'Full road',f(m.flow[i]),f(m.number[i])]} )])
$('stats').innerHTML=table(['Method','Crossing error','Count error','Capacity','Seen'],K.map(k=>[k,...['flowMSE','countMSE'].map(q=>f(batch.reduce((s,r)=>s+r.models[k][q],0)/rows.length)),r.models[k].size||'—',r.models[k].seen||'—']))
$('stats').innerHTML+=table(['Codes','Present flow / count','Future flow / count','Context flow / count'],[2,4,5,8,16].map(v=>[v,...['present','future','context'].map(k=>['flowMSE','countMSE'].map(q=>f(batch.reduce((s,r)=>s+r.models[k+v][q],0)/batch.length)).join(' / '))]))
}
for(let id of ['item','pos','traffic','budget'])$(id).onchange=draw;draw()
