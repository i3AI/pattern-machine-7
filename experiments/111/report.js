const $=id=>document.getElementById(id),names={recent:'Recent',lifetime:'Lifetime',lock:'Lock',all:'All',supplied:'Supplied',boundary:'Boundary'},labels={straight:'Straight',onlyPlus:'+ only',onlyMinus:'− only',turns:'Both turns',plus:'Straight and +',minus:'Straight and −',repeat:'All'};
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
options('seed',DATA.rows.map(r=>r.seed));$('item').value='0';
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const dirs=['North','East','South','West'],buttons=['+','−'],fmt=v=>v.toFixed(3);
function frames(x){return '<svg viewBox="0 0 354 112" width="100%" style="max-width:650px">'+x.map((v,j)=>'<rect x="'+(120*Math.floor(j/121)+j%11*10)+'" y="'+(Math.floor(j%121/11)*10)+'" width="10" height="10" fill="hsl(200,8%,'+100*v+'%)"/>').join('')+'</svg>'}
for(let [k,v] of Object.entries(labels))names['candidate_'+k]='Only subset · '+v;
function draw(){
const i=+$('item').value,r=DATA.rows[$('seed').value],t=+$('time').value,z=r,d=z.steps[t],choices=['+','−','Wait'];
let rows=[];
z.frames[i].forEach((x,j)=>{
const peaks=[0,1,2].map(t=>{let a=x.slice(t*121,t*121+121);return a.indexOf(Math.max(...a))});
const [old,v]=[0,1].map(t=>[-11,1,11,-1].indexOf(peaks[t+1]-peaks[t]));
z.lower[i][j].forEach((a,k)=>rows.push([['Left','Right'][j],['Straight',...buttons][k],...a.map(fmt),dirs[[v,(2*v-old+4)%4,old][k]]]));
});
$('demo').innerHTML='<p>After '+d.time+' trials · '+(d.goal==='meet'?'Meeting':'Gates')+' · Recent uses '+labels[d.picks.recent]+'</p>'+z.frames[i].map(frames).join('<br>')+table(['Dot','Command',...dirs,'True step'],rows)+table(['Method','Success +','Success −','Choice','Correct'],Object.entries(names).map(([k,l])=>{let m=d.models[k];return [l,...m.outputs[i].map(fmt),choices[m.choice[i]],choices[d.target[i]]]}))+ '<p>Observed success under + and − respectively · '+d.truth[i].join(', ')+'</p>';
const mean=(k,h,f)=>(DATA.rows.reduce((a,v)=>a+v[h][k][f],0)/DATA.rows.length).toFixed(f==='delay'?1:3);
$('stats').innerHTML=table(['Method','Meeting','Gates','Return','Gate delay','Return delay','Gate error','Return error'],Object.entries(names).slice(0,6).map(([k,l])=>[l,...['first','change','back'].map(h=>mean(k,h,'late')),...['delay','early'].flatMap(f=>['change','back'].map(h=>mean(k,h,f)))]));
}
$('seed').onchange=draw;$('time').oninput=draw;$('item').oninput=draw;draw();
