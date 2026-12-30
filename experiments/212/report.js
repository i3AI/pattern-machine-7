const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const keys=Object.keys(DATA.rows[0].models),f=x=>x.toFixed(5)
options('seed',DATA.rows.map(r=>r.seed));
function examples(){options('item',DATA.rows[$('seed').value].events.map((x,i)=>(x+1)+(i>=4?' · common':' · training')));$('item').value='7';draw()}
function draw(){
let r=DATA.rows[$('seed').value],i=+$('item').value,e=r.examples[i]
$('demo').innerHTML='<svg viewBox="0 0 680 120" width="100%">'+[e.truth,e.emit,e.fixed].map((v,l)=>'<text x="5" y="'+(28+34*l)+'">'+(['Actual','Live','Held'][l])+'</text>'+v.map((hit,j)=>'<circle cx="'+(110+j*35)+'" cy="'+(22+34*l)+'" r="10" fill="'+(hit?'#00776f':'#ddd')+'"/>').join('')).join('')+'</svg>'+table(['Tick','Symbol','Auxiliary','Press','Best length','Live A','Live B','Held A','Held B','Output'],e.s.map((x,j)=>[j+1,x,e.aux[j],e.u[j]?'B':'A',e.lag[j]||'Coin',...e.low[j].map(f),...e.frozen[j].map(f),e.Y[j]]))+table(['Upper model','A','B','Choice'],[...keys,'true'].map(k=>{let q=k==='true'?(e.preferred?[.1,.9]:[.9,.1]):r.models[k].q[i];return [k,...q.map(f),q[1]>q[0]?'B':'A']}))
$('stats').innerHTML=table(['Method','Training start','Training end','Common start','Common end','Loss','Recall','Bit accuracy'],keys.map(k=>[k,...['first','last','early','late','loss','recall','correct'].map(z=>f(DATA.rows.reduce((s,r)=>s+r.models[k][z],0)/20))]))
}
$('seed').onchange=examples;$('item').onchange=draw;examples()
