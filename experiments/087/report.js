const $=id=>document.getElementById(id),names={repeat:'Repeated',informed:'Given types',counts:'Counts',raw:'Raw',two:'Two links',direct:'Direct'};
$('seed').innerHTML=DATA.rows.map((r,i)=>'<option value="'+i+'">'+r.seed+'</option>').join('');$('seed').value='0';$('item').value='0';
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
function draw(){
const i=+$('item').value,r=DATA.rows[$('seed').value],s=$('size').value,w=$('world').value,d=r[s],u=d[w],ids=r.ids[i],target=(w==='signal'?r.target:r.random)[i];
$('demo').innerHTML='<p>Colors '+ids.join(' and ')+' · descriptions '+ids.map(x=>d.codes[x]).join(' and ')+' · final groups '+ids.map(x=>u.groups[d.codes[x]]).join(' and ')+' · observed fourth lamp '+target+'</p>'+u.groups.map((v,j)=>'<div style="margin:4px">Code '+j+' '+d.codes.map((x,h)=>x===j?'<span style="display:inline-block;padding:4px;margin:2px;color:white;background:'+(v?'#006e6a':'#394865')+';outline:'+(ids.includes(h)?'3px solid #fc9d32':'none')+'">'+h+'</span>':'').join('')+'</div>').join('')+table(['Training pair','Lamp 1','Lamp 2','Lamp 3','Actual'],r.lowerIds.map((a,j)=>[a.join(' and '),...d.lower.map(v=>v[j]),r.lights[j].join(', ')]))+table(['Method','Fourth lamp on'],Object.entries(names).map(([k,l])=>[l,u.models[k].outputs[i]]));
$('stats').innerHTML=table(['Method','Underlying','Observed','Loss'],Object.entries(names).map(([k,l])=>[l,...['clean','acc','loss'].map(f=>(DATA.rows.reduce((a,z)=>a+z[s][w].models[k][f],0)/DATA.rows.length).toFixed(4))]));
}
for(let id of ['world','seed','size'])$(id).onchange=draw;
$('item').oninput=draw;draw();
