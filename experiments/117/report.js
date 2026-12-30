const $=id=>document.getElementById(id),names={joint:'Joint',known:'Known',single:'Single',independent:'Independent',oracle:'Oracle'};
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
const codes=[0,1].map(h=>z.lower[i].reduce((v,a)=>v*2+Number(a[h][h+2]>a[h][h]),0));
const inputs=Array.from({length:8},(_,j)=>[Number(codes[j>>2]===j%4),Number(codes[j>>2]===3-j%4)]);
for(let m of Object.values(d.models))for(let b of [0,1])if(Math.abs(m.weights.reduce((v,w,j)=>v+w*inputs[j][b],0)-m.outputs[i][b])>1e-8)throw Error('Rule mismatch');
const goals=['Meeting','Gates'];
$('demo').innerHTML='<p>Stream trial '+d.time+' · task '+goals[d.state]+' · command '+buttons[d.action]+' · physical result '+d.outcome+' · report '+d.report+'</p>'+z.frames[i].map(frames).join('<br>')+table(['Dot','Command',...dirs,'True step'],rows)+table(['Required pair for +','Stream prediction','Test +','Test −','Joint weight'],['NN','NS','SN','SS','EE','EW','WE','WW'].map((v,j)=>[v,d.pair[j],...inputs[j],fmt(d.models.joint.weights[j])]))+'<p>Correct test decision · '+choices[r.targets[d.state][i]]+'</p>'+table(['Method','Success +','Success −','Choice','Stream forecast'],Object.entries(names).map(([k,l])=>{let m=d.models[k];return [l,...m.outputs[i].map(fmt),choices[m.choice[i]],fmt(m.value)]}));
$('stats').innerHTML=table(['Method','Different','Overall','Error'],Object.entries(names).map(([k,l])=>[l,...['different','success','error'].map(f=>(DATA.rows.reduce((s,v)=>s+v[g].models[k][f],0)/DATA.rows.length).toFixed(5))]))+'<p>Selected run · final probability on correct pair '+fmt(r[g].mass)+' · switch rates after failure and success '+r[g].estimates.map(fmt).join(', ')+'</p>';
}
$('world').onchange=draw;$('seed').onchange=draw;$('item').oninput=draw;$('time').oninput=draw;draw();
