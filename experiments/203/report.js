const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const keys=Object.keys(DATA.rows[0].models),f=x=>x.toFixed(5)
options('seed',DATA.rows.map(r=>r.seed));options('button',['A','B']);options('goal',['Off','On']);$('goal').value='1'
function seed(){options('state',DATA.rows[$('seed').value].cues.map((x,i)=>x+' · bit '+(i>>3)));draw()}
function draw(){
let r=DATA.rows[$('seed').value],i=+$('state').value,j=r.cues[i],b=+$('button').value,t=+$('goal').value
$('demo').innerHTML='<p>Symbol '+j+' is the input. The drawing shows the evaluator’s view before the 10% random flip. The table gives success probabilities for each first press.</p><svg viewBox="0 0 520 145" width="100%">'+[0,1].map(a=>'<g transform="translate(10 '+(10+70*a)+')"><rect width="500" height="52" rx="10" fill="#f3f1eb"/><text x="12" y="32">Cue '+(i>>3)+' → press '+(a?'B':'A')+' → blank → press '+(b?'B':'A')+' → light</text><circle cx="455" cy="26" r="16" fill="'+((i>>3)^a^b?'#ffbf49':'#475466')+'"/></g>').join('')+'</svg>'+table(['Method','Code','A','B','Choice'],[...keys,'optimal'].map(k=>{let m=r.models[k],q=[b,b+2].map(h=>{let v=(m?m.q:r.truth)[i][h];return t?v:1-v});return [k,m?m.mapping[j]:'—',...q.map(f),q[1]>q[0]?'B':'A']}))
}
$('stats').innerHTML=table(['Method','Groups','Success','Error','Mixed'],keys.map(k=>[k,...['n','success','error','mixed'].map(x=>f(DATA.rows.reduce((s,r)=>s+r.models[k][x],0)/20))]))
$('seed').onchange=seed;for(let id of ['button','state','goal'])$(id).onchange=draw;seed()
