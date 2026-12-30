const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const keys=Object.keys(DATA.rows[0].models),f=x=>x.toFixed(4)
options('seed',DATA.rows.map(r=>r.seed))
function seed(){let r=DATA.rows[$('seed').value];options('item',r.events.map((e,i)=>(e+1)+' · '+r.length[i]+' presses'));$('item').value='7';draw()}
function draw(){
let r=DATA.rows[$('seed').value],i=+$('item').value,s=r.symbols[i],b=r.buttons[i],v=r.preferred[i]
$('demo').innerHTML='<svg viewBox="0 0 540 92" width="100%">'+s.map((x,j)=>'<g transform="translate('+90*j+' 4)"><rect width="81" height="78" rx="10" fill="'+(j>=s.length-r.length[i]?'#bde6df':'#eee')+'"/><text x="40" y="30" text-anchor="middle">'+x+'</text><text x="40" y="60" text-anchor="middle">'+(b[j]?'B':'A')+'</text></g>').join('')+'</svg><p>Green shows the true event, hidden during training. Observed output '+r.observed[i]+'.</p>'+table(['Length','Local score','Global score','A','B'],r.lagp[i].map((p,h)=>[h||'Coin',f(r.evidence[i][h]),f(r.globalEvidence[i][h]),...p.map(f)]))+table(['Method','A','B','Choice'],[...keys,'true'].map(k=>{let q=k==='true'?(v?[.1,.9]:[.9,.1]):r.models[k].q[i];return [k,...q.map(f),q[1]>q[0]?'B':'A']}))
}
$('stats').innerHTML=table(['Method','Early success','Late success','Early loss','Late loss','Late error'],keys.map(k=>[k,...['early.success','late.success','early.loss','late.loss','late.error'].map(z=>{let [t,x]=z.split('.');return f(DATA.rows.reduce((s,r)=>s+r.models[k][t][x],0)/20)})]))
$('seed').onchange=seed;$('item').onchange=draw;seed()
