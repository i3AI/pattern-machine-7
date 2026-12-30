const $=id=>document.getElementById(id),rows=DATA.rows;
const names={learned:'Selected',change:'Fixed change',current:'Fixed current',pooled:'Pooled',own:'Own',ridge:'Direct ridge',given:'Given',full:'Full'};
const rules=['Off to on','On to off','Changed','Both on','Current on','Earlier on','Either on'];
function options(id,items){$(id).innerHTML=items.map((v,i)=>'<option value="'+i+'">'+v+'</option>').join('');$(id).value='0'}
options('trial',rows.map(r=>r.seed));options('device',Array.from({length:12},(_,i)=>i+1));options('bit',rules);$('bit').value='6';
function draw(){
 const data=rows.map(r=>r[$('world').value]),r=data[$('trial').value],i=+$('device').value,j=$('tick').value-1,b=+$('bit').value;
 const q=r.menus.learned[b],rule=k=>rules[k-1];
 const table=(head,lines)=>'<div class="scroll"><table><tr>'+head.map(k=>'<th>'+k+'</th>').join('')+'</tr>'+lines.map(a=>'<tr>'+a.map(k=>'<td>'+k+'</td>').join('')+'</tr>').join('')+'</table></div>';
 $('picture').innerHTML='<p>Earlier and current votes, then the inspected message. Teal columns are peers used by the inspected rule. Orange is the target.</p><svg style="width:100%" viewBox="0 0 768 86">'+r.input[j].map((p,h)=>'<g transform="translate('+h*64+',0)"><rect width="61" height="84" rx="5" fill="'+(h==i?'#b44424':q.map[h]==q.map[i]?'#007973':'#56616c')+'"/><g fill="white" text-anchor="middle"><text x="30" y="20">'+(h+1)+'</text><text x="30" y="46">'+['0 → 0','0 → 1','1 → 0','1 → 1'][p]+'</text><text x="30" y="72">'+((p&&((b+1)>>(p-1)&1))?'Yes':'No')+'</text></g></g>').join('')+'</svg>';
 $('pairs').innerHTML='<p>Target '+(i+1)+' · next vote '+r.vote[j][i]+' · actual state '+r.actual[j][i]+'. 1 means on.</p>'+table(['Forecast','Message','Chance on'],Object.entries(r.models).map(([k,v])=>[names[k],v.bit?rule(v.bit):'—',(100*v.samples[j][i]).toFixed(2)+'%']))+table(['Learned groups','Selection error','Chance on'],r.menus.learned.map(v=>[rule(v.bit),v.validation.toFixed(5),(100*v.samples[j][i]).toFixed(2)+'%']));
 $('stats').innerHTML=table(['Method','Actual state','Noisy vote'],Object.entries(names).map(([k,l])=>[l,...['error','noisy'].map(f=>(data.reduce((s,t)=>s+t.models[k][f],0)/data.length).toFixed(5))]));
}
for(const k of ['trial','device','tick','bit','world'])$(k).onchange=draw;
draw();
