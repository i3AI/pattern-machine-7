const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const rows=DATA.rows,W=['cycle','word','track','noise'],K=Object.keys(rows[0].cycle.models),f=x=>x.toFixed(4)
options('world',W);$('world').value='2';options('item',rows.map(r=>r.seed));options('pos',Array.from({length:12},(_,i)=>i+1))
function draw(){
let w=W[+$('world').value],r=rows[+$('item').value][w],i=+$('pos').value
$('demo').innerHTML='<p>Twelve readings '+r.inputs[i].join('')+' · Outcomes '+r.truth[i].join('')+'</p><svg width="100%" viewBox="0 0 600 184"><path d="M0 92 H600" stroke="#143342"/>'+['hidden','reset'].map((k,b)=>r[k][i].map((v,j)=>'<rect x="'+(j*50+5+b*20)+'" y="'+(92-Math.max(v,0)*88)+'" height="'+(88*Math.abs(v))+'" width="18" fill="'+(b?'#e69c42':'#239780')+'"/>').join('')).join('')+'</svg>'+table(['Method','Next','Second','Third','Fourth'],K.map(k=>[k,...r.models[k].prob[i].map(f)]))
$('stats').innerHTML=table(['Method','Paired next','Paired fourth','All next','All fourth'],K.map(k=>[k,...['paired','full'].flatMap(c=>[0,3].map(j=>k==='reset'&&c==='full'?'—':f(rows.reduce((s,x)=>s+x[w].models[k][c][j],0)/rows.length)))]))
}
for(let id of ['item','pos','world'])$(id).onchange=draw;draw()
