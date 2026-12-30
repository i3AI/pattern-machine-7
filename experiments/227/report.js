const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const rows=DATA.rows,K=Object.keys(rows[0].models),fmt=x=>(100*x).toFixed(2)+'%'
options('item',rows.map(r=>r.seed));options('model',K);options('device',rows[0].X.map((_,i)=>i+1));options('goal',rows[0].goals.map(g=>g.map(v=>v+1).join(' or ')))
function draw(){
let r=rows[+$('item').value],g=+$('goal').value,t=+$('device').value,x=r.X[t]
function read(k){let m=r.models[k],i=k==='random'?0:m.first[g],b=k==='random'?[1,1]:m.second[g],j=b[x[i]],a=m.buttons[g][t],y=r.Y[t][a];return {i,b,j,a,y,m}}
let {i,b}=read(K[+$('model').value])
$('demo').innerHTML='<svg width="100%" viewBox="0 0 560 145"><rect x="10" y="48" width="155" height="46" rx="9" fill="#dae9ec"/><text x="87" y="77" text-anchor="middle">Light '+(i+1)+'</text>'+b.map((j,v)=>'<path d="M165 71 L330 '+(34+73*v)+'" stroke="#274353"/><rect x="330" y="'+(10+73*v)+'" width="215" height="48" rx="8" fill="'+(v===x[i]?'#83d5b6':'#eee')+'"/><text x="435" y="'+(40+73*v)+'" text-anchor="middle">'+(v?'On':'Off')+' → read light '+(1+j)+'</text>').join('')+'</svg>'+table(['Policy','Light = value','A','B','C','Press','Outcome','Win'],K.map(k=>{let {i,j,a,y,m}=read(k);return [k,(i+1)+' = '+x[i]+', '+(j+1)+' = '+x[j],...m.prob[g][t].map(fmt),'ABC'[a],y+1,r.goals[g].includes(y)?'Yes':'No']}))
}
$('stats').innerHTML=table(['Policy','Success','Second question changes'],K.map(k=>[k,...['score','different'].map(c=>k==='random'&&c==='different'?'0%':fmt(rows.reduce((s,r)=>s+r.models[k][c],0)/rows.length))]))
for(let id of ['item','goal','device','model'])$(id).onchange=draw;draw()
