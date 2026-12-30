const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));$('item').value='0';
const names={repeat:'Repeat',counts:'Counts',raw:'Raw',given:'Given',recode:'Recode',parity:'Parity'},digits=(x,b)=>x.toString(b).padStart(3,'0');
function draw(){
let r=DATA.rows[$('seed').value],d=r.checks[+$('time').value],i=+$('item').value,p=[r.a[i],r.b[i]],keys=p.flatMap(x=>[...digits(x,4)].map(Number));
$('demo').innerHTML='<svg viewBox="0 0 510 125" width="100%">'+[keys,keys.map(x=>d.code[x]),keys.map(x=>r.classes[x])].map((row,j)=>'<text x="0" y="'+(j*40+25)+'">'+['Keys','Learned','True'][j]+'</text>'+row.map((x,k)=>'<g transform="translate('+(90+k*65+(k>2?25:0))+','+(j*40)+')"><rect width="58" height="35" rx="4" fill="'+(j===0?'#384155':x?'#00776f':'#676973')+'"/><text x="29" y="23" fill="white" text-anchor="middle">'+x+'</text></g>').join('')).join('')+'</svg>'+table(['Adjacent keys','Drum probability','True drum'],keys.slice(1).map((x,j)=>[keys[j]+' → '+x,d.lower[keys[j]][x].toFixed(3),r.classes[keys[j]]^r.classes[x]]))+table(['Method','Triples','Groups used','Bell probability','True bell'],Object.entries(names).map(([k,l])=>{let m=d.models[k],w=p.map(x=>k==='raw'?digits(x,4):[...digits(x,4)].map(v=>(k==='given'?r.classes:d.code)[v]).join(''));return [l,w.join(' → '),w.map(v=>m.groups[parseInt(v,k==='raw'?4:2)]).join(' → '),m.outputs[i].toFixed(4),r.truth[i]]}));
}
$('stats').innerHTML=table(['Model',16,64,128,'Live'],Object.entries(names).map(([k,l])=>[l,...[0,1,2,3].map(j=>(DATA.rows.reduce((s,x)=>s+(j===3?x.stream[k]:x.checks[j].models[k].error),0)/DATA.rows.length).toFixed(4))]));
for(let id of ['time','seed'])$(id).onchange=draw;
$('item').oninput=draw;draw();
