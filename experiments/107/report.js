const $=id=>document.getElementById(id),names={repeat:'Repeat',straight:'Straight',direct:'Direct',last:'Last',ideal:'Ideal',physics:'Physics'};
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
options('seed',DATA.rows.map(r=>r.seed));$('item').value='0';
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const dirs=['North','East','South','West'],buttons=['+','−'],fmt=v=>v.toFixed(3);
function frames(x){return '<svg viewBox="0 0 354 112" width="100%" style="max-width:650px">'+x.map((v,j)=>'<rect x="'+(120*Math.floor(j/121)+j%11*10)+'" y="'+(Math.floor(j%121/11)*10)+'" width="10" height="10" fill="hsl(200,8%,'+100*v+'%)"/>').join('')+'</svg>'}
function draw(){
const i=+$('item').value,h=$('world').value,z=DATA.rows[$('seed').value][h],j=+$('cmd').value;
$('demo').innerHTML=frames(z.frames[i])+'<p>Goal '+dirs[z.goal[i]]+' · '+buttons[j]+' reaches '+dirs[z.target[i][j+1]]+'</p>'+table(['Command',...dirs,'True step'],z.lower[i].map((a,k)=>[['Straight',...buttons][k],...a.map(fmt),dirs[z.target[i][k]]]))+table(['Method',...dirs,'Choice','Reached'],Object.entries(names).map(([k,l])=>{let m=z.models[k],c=m.choice[i];return [l,...m.outputs[i][j].map(fmt),buttons[c],dirs[z.target[i][1+c]]]}));
$('stats').innerHTML=table(['Method','Error','Accuracy','Success'],Object.entries(names).map(([k,l])=>[l,...['error','accuracy','success'].map(f=>(DATA.rows.reduce((s,v)=>s+v[h].models[k][f],0)/DATA.rows.length).toFixed(5))]));
}
for(let id of ['world','seed','cmd'])$(id).onchange=draw;
$('item').oninput=draw;draw();
