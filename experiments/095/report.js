const $=id=>document.getElementById(id),names={};
for(const [m,l] of Object.entries({once:'Once',reuse:'Reuse'}))for(const [k,n] of Object.entries({value:'Decision value',active:'Information',random:'Random',entropy:'Lamp uncertainty',greedy:'Greedy'}))names[m+'_'+k]=l+' · '+n;
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
options('seed',DATA.rows.map(r=>r.seed));options('model',Object.values(names));$('tick').value='6';
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
function draw(){
const i=+$('item').value,r=DATA.rows.map(z=>z[$('world').value]),d=r[$('seed').value],m=d.models[Object.keys(names)[$('model').value]],t=$('tick').value-1,e=m.examples[t][i],used=m.examples.slice(0,t).map(v=>v[i].button);
$('demo').innerHTML='<svg viewBox="0 0 800 187" width="100%">'+e.p.map((v,h)=>'<rect x="'+(h*50+5)+'" y="'+(155-140*v)+'" width="40" height="'+140*v+'" fill="'+(e.button===h?'#b8451d':used.includes(h)?'#babbbc':'#007c72')+'"/><path stroke="black" stroke-width="3" d="M'+(h*50+3)+' '+(155-140*d.truth[i][h])+'h44"/><text x="'+(h*50+25)+'" y="178" text-anchor="middle">'+(h+1)+'</text>').join('')+'</svg><p>History (button → lamp) '+m.examples.slice(0,t).map(v=>(v[i].button+1)+' → '+v[i].actual).join(', ')+'</p>'+table(['Method','Button','Stop now','Forecast','True chance','Lamp'],Object.entries(names).map(([id,l])=>{let v=d.models[id].examples[t][i];return [l,v.button+1,v.decision+1,v.p[v.button],v.chance,v.actual]}));
$('stats').innerHTML=table(['Method','Expected','Actual','Best','Error','Specialist'],Object.entries(names).map(([id,l])=>[l,...['success','real','best','brier','special'].map(f=>(r.reduce((s,v)=>s+v.models[id].steps[t][f],0)/r.length).toFixed(4))]));
}
for(let id of ['world','seed','model','item'])$(id).onchange=draw;
$('tick').oninput=draw;draw();
