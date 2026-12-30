const $=id=>document.getElementById(id),names={original:'Original',hard:'Hard',shrink:'Lower confidence',read:'Soft read',train:'Soft training',soft:'Both',constant:'Constant'};
$('seed').innerHTML=DATA.rows.map((r,i)=>'<option value="'+i+'">'+r.seed+'</option>').join('');$('seed').value='0';$('item').value='0';
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
function draw(){
const i=+$('item').value,r=DATA.rows[$('seed').value],s=$('size').value,w=$('world').value,d=r[s],u=d[w],ids=r.ids[i],target=(w==='signal'?r.target:r.random)[i];
$('demo').innerHTML='<p>Colors '+ids.join(' and ')+' · observed fourth lamp '+target+'</p>'+table(['Color',0,1,2,3,4,5,6,7],ids.map(x=>[x,...d.freq[x].map(v=>'<div style="background:rgba(0,135,122,'+v*.5+')">'+(100*v).toFixed(1)+'%</div>')]))+table(['Training pair','Lamp 1','Lamp 2','Lamp 3','Actual'],r.lowerIds.map((a,j)=>[a.join(' and '),...d.lower.map(v=>v[j]),r.lights[j].join(', ')]))+table(['Method','Fourth lamp on'],Object.entries(names).map(([k,l])=>[l,u.models[k].outputs[i]]));
$('stats').innerHTML=table(['Method','Accuracy','Loss','Brier'],Object.entries(names).map(([k,l])=>[l,...['acc','loss','brier'].map(f=>(DATA.rows.reduce((a,z)=>a+z[s][w].models[k][f],0)/DATA.rows.length).toFixed(4))]));
}
for(let id of ['world','seed','size'])$(id).onchange=draw;
$('item').oninput=draw;draw();
