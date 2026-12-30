const $=id=>document.getElementById(id),names={selected:'Selected',fixed:'Fixed',straight:'Straight',onlyPlus:'+ only',onlyMinus:'− only',turns:'Both turns',plus:'Straight and +',minus:'Straight and −',repeat:'All'};
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
options('seed',DATA.rows.map(r=>r.seed));$('item').value='0';
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const dirs=['North','East','South','West'],buttons=['+','−'],fmt=v=>v.toFixed(3);
function frames(x){return '<svg viewBox="0 0 354 112" width="100%" style="max-width:650px">'+x.map((v,j)=>'<rect x="'+(120*Math.floor(j/121)+j%11*10)+'" y="'+(Math.floor(j%121/11)*10)+'" width="10" height="10" fill="hsl(200,8%,'+100*v+'%)"/>').join('')+'</svg>'}
function draw(){
const i=+$('item').value,h=$('world').value,r=DATA.rows[$('seed').value],g=$('goal').value,z=r[h],d=z[g],choices=['+','−','Wait'];
let rows=[];
z.frames[i].forEach((x,j)=>{
const peaks=[0,1,2].map(t=>{let a=x.slice(t*121,t*121+121);return a.indexOf(Math.max(...a))});
const [old,v]=[0,1].map(t=>[-11,1,11,-1].indexOf(peaks[t+1]-peaks[t]));
z.lower[i][j].forEach((a,k)=>rows.push([['Left','Right'][j],['Straight',...buttons][k],...a.map(fmt),dirs[[v,(2*v-old+4)%4,old][k]]]));
});
$('demo').innerHTML=z.frames[i].map(frames).join('<br>')+table(['Dot','Command',...dirs,'True step'],rows)+table(['Method','Success +','Success −','Choice','Correct'],Object.entries(names).map(([k,l])=>{let m=d.models[k];return [l,...m.outputs[i].map(fmt),choices[m.choice[i]],choices[d.target[i]]]}))+ '<p>Observed success under + and − respectively · '+d.truth[i].join(', ')+'</p><p>Selected '+names[r.chosen[g]]+' · Fixed '+names[r.fixed]+'</p>'+table(['Forecasts','Meeting training error','Gate training error'],Object.keys(r.loss.meet).map(k=>[names[k],fmt(r.loss.meet[k]),fmt(r.loss.gate[k])]));
$('stats').innerHTML=table(['Method','Error','Possible','Overall'],Object.entries(names).map(([k,l])=>[l,...['error','possible','success'].map(f=>(DATA.rows.reduce((s,v)=>s+v[h][g].models[k][f],0)/DATA.rows.length).toFixed(5))]));
}
for(let id of ['goal','world','seed'])$(id).onchange=draw;
$('item').oninput=draw;draw();
