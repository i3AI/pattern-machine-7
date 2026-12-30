const $=id=>document.getElementById(id),names={learned:'Learned',assigned:'Assigned',uniform:'Uniform',wrong:'Wrong'};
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
$('demo').innerHTML='<p>Stream trial '+d.time+' · task '+goals[d.state]+' · command '+buttons[d.action]+' · physical result '+d.outcome+' · report '+d.report+'</p>'+z.frames[i].map(frames).join('<br>')+table(['Dot','Command',...dirs,'True step'],rows)+'<p>Correct test decision · '+choices[r.targets[d.state][i]]+' · predicted turn and straight directions for the stream trial · '+['EE','EW','WE','WW'][d.codes[0]]+' and '+['NN','NS','SN','SS'][d.codes[1]]+'</p>'+table(['Method','Success +','Success −','Choice','Stream forecast'],Object.entries(names).map(([k,l])=>{let m=d.models[k];return [l,...m.outputs[i].map(fmt),choices[m.choice[i]],fmt(m.value)]}));
$('stats').innerHTML=table(['Method','Different','Overall','Error'],Object.entries(names).map(([k,l])=>[l,...['different','success','error'].map(f=>(DATA.rows.reduce((s,v)=>s+v[g].models[k][f],0)/DATA.rows.length).toFixed(5))]));
const labels=['Left turn','Right turn','Left straight','Right straight'];
const sets=r.subsets.map(a=>a.map(v=>labels[v]).join(' / '));
$('demo').innerHTML+=table(['First pair','Second pair','Weight before trial'],r.pairs.map(([a,b],j)=>[sets[a],sets[b],fmt(d.mass[j])]));
$('stats').innerHTML+='<p>Final weight on correct assignment for this run · '+fmt(r[g].mass)+'</p>'+table(['Winning input pair','Signal values','Learned +','Learned −'],r[g].entries.flatMap((v,j)=>['00','01','10','11'].map((bits,b)=>[sets[r.pairs[r[g].top][j]],bits,...v.slice(b*2,b*2+2).map(fmt)])));
}
$('world').onchange=draw;$('seed').onchange=draw;$('item').oninput=draw;$('time').oninput=draw;draw();
