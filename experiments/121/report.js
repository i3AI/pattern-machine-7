const $=id=>document.getElementById(id),names={shared:'Shared',whole:'Whole',flat:'Flat',motion:'Motion'};
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
options('seed',DATA.rows.map(r=>r.seed));$('item').value='0';
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const dirs=['North','East','South','West'],buttons=['+','−'],fmt=v=>v.toFixed(3);
function frames(x){return '<svg viewBox="0 0 354 112" width="100%" style="max-width:650px">'+x.map((v,j)=>'<rect x="'+(120*Math.floor(j/121)+j%11*10)+'" y="'+(Math.floor(j%121/11)*10)+'" width="10" height="10" fill="hsl(200,8%,'+100*v+'%)"/>').join('')+'</svg>'}
function draw(){
const i=+$('item').value,r=DATA.rows[$('seed').value],z=r,t=+$('time').value,d=r.shared.examples[t],choices=['+','−','Wait'];
let rows=[];
z.frames[i].forEach((x,j)=>{
const peaks=[0,1,2].map(t=>{let a=x.slice(t*121,t*121+121);return a.indexOf(Math.max(...a))});
const [old,v]=[0,1].map(t=>[-11,1,11,-1].indexOf(peaks[t+1]-peaks[t]));
for(let model of ['lowerShared','lower'])z[model][i][j].forEach((a,k)=>rows.push([model==='lower'?'Whole':'Shared',['Left','Right'][j],['Straight',...buttons][k],...a.map(fmt),dirs[[v,(2*v-old+4)%4,old][k]]]));
});
const goals=['Meeting','Gates'];
$('demo').innerHTML='<p>Stream trial '+d.time+' · task '+goals[d.state]+' · command '+buttons[d.action]+' · physical result '+d.outcome+' · report '+d.report+'</p>'+z.frames[i].map(frames).join('<br>')+table(['Model','Dot','Command',...dirs,'True step'],rows)+'<p>Correct test decision · '+choices[r.targets[d.state][i]]+'</p>';
const bits=a=>a.map(x=>x.toString(2).padStart(2,'0')).join(' ');
$('demo').innerHTML+=table(['Method','Test bits','Success +','Success −','Choice','Stream bits','Stream forecast'],Object.entries(names).map(([k,l])=>{let e=r[k].examples[t],m=e.models.learned;return [l,bits(r[k].codes[i]),...m.outputs[i].map(fmt),choices[m.choice[i]],bits(e.codes),fmt(m.value)]}));
$('stats').innerHTML=table(['Method','Different','Overall','Error','Bright bit match'],Object.entries(names).map(([k,l])=>[l,...['different','success','error','bright'].map(f=>(DATA.rows.reduce((s,v)=>s+(f==='bright'?v.diagnostics[k][f]:v[k].models.learned[f]),0)/DATA.rows.length).toFixed(5))]));
}
$('seed').onchange=draw;$('item').oninput=draw;$('time').oninput=draw;draw();
