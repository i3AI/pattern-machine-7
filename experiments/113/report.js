const $=id=>document.getElementById(id),names={first:'First',last:'Last',best:'Best',random:'Random',recent:'Recent'},labels={straight:'Straight',onlyPlus:'+ only',onlyMinus:'− only',turns:'Both turns',plus:'Straight and +',minus:'Straight and −',repeat:'All'};
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
options('seed',DATA.rows.map(r=>r.seed));$('item').value='0';
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const dirs=['North','East','South','West'],buttons=['+','−'],fmt=v=>v.toFixed(3);
function frames(x){return '<svg viewBox="0 0 354 112" width="100%" style="max-width:650px">'+x.map((v,j)=>'<rect x="'+(120*Math.floor(j/121)+j%11*10)+'" y="'+(Math.floor(j%121/11)*10)+'" width="10" height="10" fill="hsl(200,8%,'+100*v+'%)"/>').join('')+'</svg>'}
function draw(){
const i=+$('item').value,r=DATA.rows[$('seed').value],g=$('goal').value,z=r,choices=['+','−','Wait'];
let rows=[];
z.frames[i].forEach((x,j)=>{
const peaks=[0,1,2].map(t=>{let a=x.slice(t*121,t*121+121);return a.indexOf(Math.max(...a))});
const [old,v]=[0,1].map(t=>[-11,1,11,-1].indexOf(peaks[t+1]-peaks[t]));
z.lower[i][j].forEach((a,k)=>rows.push([['Left','Right'][j],['Straight',...buttons][k],...a.map(fmt),dirs[[v,(2*v-old+4)%4,old][k]]]));
});
const answer=r.truth[g][i],target=answer[0]?0:answer[1]?1:2;
$('demo').innerHTML='<p>Correct decision · '+choices[target]+' · success under + and − respectively · '+answer.join(', ')+'</p>'+z.frames[i].map(frames).join('<br>')+table(['Dot','Command',...dirs,'True step'],rows)+table(['Trial','Forecasts','Validation error','Success +','Success −','Choice','Kept by'],r.archive.map((m,j)=>[m.time,labels[m.key],m.validation===undefined?'—':fmt(m.validation),...m.outputs[i].map(fmt),choices[m.choice[i]],Object.entries(r.selected).filter(v=>v[1]===j).map(v=>names[v[0]]).concat(r.oracle[g]===j?['Retrospective best']:[]).join(', ')]));
$('stats').innerHTML=table(['Method','Meeting','Gates','Better','Equal'],Object.entries(names).map(([k,l])=>[l,...['meet','gate','better','mean'].map(f=>(DATA.rows.reduce((s,v)=>s+v.models[k][f],0)/DATA.rows.length).toFixed(5))]));
}
$('goal').onchange=draw;$('seed').onchange=draw;$('item').oninput=draw;draw();
