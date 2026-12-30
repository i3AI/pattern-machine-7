const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));$('item').value='0';
const names={upper:'Upper',flat:'Flat',lower:'Lower',raw:'Raw',flatMenu:'Flat menu',multi:'Multi',substitute:'Substitute',given:'Given'},features=['Upper','Flat','Favored',...['Learned','True','Substitute','Key'].flatMap(x=>[1,2,3].map(i=>x+' '+i)),'History'];
function draw(){
let r=DATA.rows[$('seed').value],n=$('family').value,d=r[n],j=+$('item').value,i=d.test[j],keys=[...i.toString(4).padStart(3,'0')].map(Number);
$('demo').innerHTML='<svg viewBox="0 0 440 130" width="100%">'+[keys,keys.map(x=>r.code[x]),keys.map(x=>r.classes[x]),keys.map(x=>r.alternative[x])].map((row,j)=>'<text x="0" y="'+(j*32+22)+'">'+['Keys','Learned','True','Different pairing'][j]+'</text>'+row.map((x,t)=>'<g transform="translate('+(150+t*92)+','+(j*32)+')"><rect width="85" height="29" rx="4" fill="'+(!j?'#384155':x?'#00776f':'#676973')+'"/><text x="42" y="21" fill="white" text-anchor="middle">'+x+'</text></g>').join('')).join('')+'</svg>'+table(['Model','Input','Key 0','Key 1','Key 2','Key 3'],['four','flat','truth'].map((k,t)=>[['Four delays','Flat','Truth'][t],t?keys.join(''):r.pre.inputs[i].toString(2).padStart(3,'0'),...r.pre[k][i].map(x=>x.toFixed(3))]))+table(['Method','Selected input','Chance 1 is better','Choice','Better action'],Object.entries(names).map(([k,l])=>{let m=d.models[k],p=m.outputs[j];return [l,features[m.feature]+' = '+r.features[m.feature][i],p.toFixed(4),+(p>.5),d.best[i]]}))+'<details><summary>16 training decisions</summary>'+table(['Keys','Action','Reward'],d.train.map((v,i)=>[v.toString(4).padStart(3,'0'),d.action[i],d.reward[i]]))+'</details>';
$('stats').innerHTML=table(['Method','Accuracy','Expected reward'],Object.entries(names).map(([k,l])=>[l,...['accuracy','reward'].map(w=>(DATA.rows.reduce((s,x)=>s+x[n].models[k][w],0)/DATA.rows.length).toFixed(4))]));
}
for(let id of ['family','seed'])$(id).onchange=draw;
$('item').oninput=draw;draw();
