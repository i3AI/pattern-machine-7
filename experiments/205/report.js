const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const keys=Object.keys(DATA.rows[0].models),f=x=>x.toFixed(5)
options('seed',DATA.rows.map(r=>r.seed));options('item',DATA.rows[0].events.map(x=>x+1));$('item').value='9'
function draw(){
let r=DATA.rows[$('seed').value],i=+$('item').value,e=r.examples[i]
$('demo').innerHTML='<svg viewBox="0 0 680 84" width="100%">'+[e.truth,e.emit].map((v,l)=>'<text x="5" y="'+(28+34*l)+'">'+(l?'Emitted':'Actual')+'</text>'+v.map((hit,j)=>'<circle cx="'+(110+j*35)+'" cy="'+(22+34*l)+'" r="10" fill="'+(hit?'#00776f':'#ddd')+'"/>').join('')).join('')+'</svg>'+table(['Tick','Symbol','Auxiliary','Press','Best length','A','B','Lower bit','Upper bit'],e.s.map((x,j)=>[j+1,x,e.aux[j],e.u[j]?'B':'A',e.lag[j]||'Coin',...e.low[j].map(f),e.y[j],e.Y[j]]))+table(['Upper model','A','B','Choice'],[...keys,'true'].map(k=>{let q=k==='true'?(e.preferred?[.1,.9]:[.9,.1]):r.models[k].q[i];return [k,...q.map(f),q[1]>q[0]?'B':'A']}))
}
$('stats').innerHTML=table(['Method','Early success','Late success','Early loss','Late loss','Upper updates'],keys.map(k=>[k,...['early.success','late.success','early.loss','late.loss'].map(z=>{let [t,x]=z.split('.');return f(DATA.rows.reduce((s,r)=>s+r.models[k][t][x],0)/20)}),Math.round(DATA.rows.reduce((s,r)=>s+r.models[k].processed,0)/20)]))
$('seed').onchange=draw;$('item').onchange=draw;draw()
