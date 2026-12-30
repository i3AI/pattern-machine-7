const $=id=>document.getElementById(id),names={learned:'Learned',known:'Known',pooled:'Pooled',tagged:'Tagged'};
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
options('seed',DATA.rows.map(r=>r.seed));$('item').value='0';
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const dirs=['North','East','South','West'],buttons=['+','−'],fmt=v=>v.toFixed(3);
function frames(x){return '<svg viewBox="0 0 354 112" width="100%" style="max-width:650px">'+x.map((v,j)=>'<rect x="'+(120*Math.floor(j/121)+j%11*10)+'" y="'+(Math.floor(j%121/11)*10)+'" width="10" height="10" fill="hsl(200,8%,'+100*v+'%)"/>').join('')+'</svg>'}
function draw(){
const i=+$('item').value,r=DATA.rows[$('seed').value],g=$('world').value,z=r,d=r[g].examples[$('time').value],choices=['+','−','Wait'];
let rows=[];
z.frames[i].forEach((x,j)=>{
const peaks=[0,1,2].map(t=>{let a=x.slice(t*121,t*121+121);return a.indexOf(Math.max(...a))});
const [old,v]=[0,1].map(t=>[-11,1,11,-1].indexOf(peaks[t+1]-peaks[t]));
z.lower[i][j].forEach((a,k)=>rows.push([['Left','Right'][j],['Straight',...buttons][k],...a.map(fmt),dirs[[v,(2*v-old+4)%4,old][k]]]));
});
const goals=['Meeting','Gates'];
$('demo').innerHTML='<p>Stream trial '+d.time+' · task '+goals[d.state]+' · command '+buttons[d.action]+' · physical result '+d.outcome+' · report '+d.report+'</p>'+z.frames[i].map(frames).join('<br>')+table(['Dot','Command',...dirs,'True step'],rows)+'<p>Correct test decision · '+choices[r.targets[d.state][i]]+' · predicted turn and straight directions for the stream trial · '+['EE','EW','WE','WW'][d.codes[0]]+' and '+['NN','NS','SN','SS'][d.codes[1]]+'</p>'+table(['Method','Meeting weight','Success +','Success −','Choice','Stream forecast'],Object.entries(names).map(([k,l])=>{let m=d.models[k];return [l,m.weight===null?'—':fmt(m.weight),...m.outputs[i].map(fmt),choices[m.choice[i]],fmt(m.value)]}));
$('stats').innerHTML=table(['Method','Different','Overall','Error'],Object.entries(names).map(([k,l])=>[l,...['different','success','error'].map(f=>(DATA.rows.reduce((s,v)=>s+v[g].models[k][f],0)/DATA.rows.length).toFixed(5))]))+'<h3>Final tables for this run</h3>'+table(['Left and right','Learned +','Learned −','True +','True −'],['EE','EW','WE','WW','NN','NS','SN','SS'].map((v,j)=>[v,...r[g].entries[j>>2].slice(2*(j%4),2*(j%4)+2).map(fmt),Number(j%4===1),Number(j%4===2)]));
}
$('world').onchange=draw;$('seed').onchange=draw;$('item').oninput=draw;$('time').oninput=draw;draw();
