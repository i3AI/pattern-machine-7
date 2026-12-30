const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=Object.keys(R[0].models),med=a=>{a.sort((a,b)=>a-b);return (a[9]+a[10])/2}
options('item',R.map((r,i)=>r.seed+(i<20?' ordinary':' selected')));$('item').value='20'
function draw(){
 const r=R[$('item').value],i=$('path').value
 $('demo').innerHTML=table(['Model','Lamp zero','Lamp one','Extra reads'],[['Actual',...r.actual[i],'—'],['Old model',r.models.separate.pred[i][0],'—','—'],...K.map(k=>[k,...r.models[k].pred[i],r.models[k].reads])])+'<h4>Repair decisions</h4>'+(r.models.repair.trace.map(t=>'<p>For '+t.path+' lamp '+t.lamp+' was '+t.truth+' but predicted '+t.pred+'. Split '+(t.left||'empty')+' from '+(t.right||'empty')+' by checking '+(t.ending?'after '+t.ending:'immediately')+'.</p>').join('')||'<p>No split required.</p>')
}
function reset(){const r=R[$('item').value];options('path',r.paths.map(x=>x||'empty'));$('path').value=String(r.paths.length-1);draw()}
$('stats').innerHTML=['Ordinary','Selected'].map((s,i)=>'<h3>'+s+'</h3>'+table(['Model','Exact / 20','Reads','New reads','Entries','Calls','Pairs'],K.map(k=>{const a=R.slice(i*20,i*20+20).map(r=>r.models[k]);return [k,a.filter(m=>m.exact).length,...['reads','new','entries','calls','visits'].map(j=>med(a.map(m=>m[j])))]}))).join('')
$('item').onchange=reset;$('path').onchange=draw;reset()
