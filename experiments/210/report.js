const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const keys=Object.keys(DATA.rows[0].exposed.models),f=x=>x.toFixed(5)
options('seed',DATA.rows.map(r=>r.seed));options('condition',['Symmetric','Exposed']);$('condition').value='1'
function examples(){let h=+$('condition').value?'exposed':'symmetric';options('item',DATA.rows[$('seed').value][h].events.map((x,i)=>(x+1)+(i>=3&&i<=7?' · long':'')));$('item').value='7';draw()}
function draw(){
let h=+$('condition').value?'exposed':'symmetric',r=DATA.rows[$('seed').value][h],i=+$('item').value,e=r.examples[i]
$('demo').innerHTML='<svg viewBox="0 0 680 84" width="100%">'+[e.truth,e.emit].map((v,l)=>'<text x="5" y="'+(28+34*l)+'">'+(l?'Emitted':'Actual')+'</text>'+v.map((hit,j)=>'<circle cx="'+(110+j*35)+'" cy="'+(22+34*l)+'" r="10" fill="'+(hit?'#00776f':'#ddd')+'"/>').join('')).join('')+'</svg>'+table(['Tick','Symbol','Auxiliary','Press','Best length','A','B','Separate A','Separate B','Output'],e.s.map((x,j)=>[j+1,x,e.aux[j],e.u[j]?'B':'A',e.lag[j]||'Coin',...e.low[j].map(f),...e.sep[j].map(f),e.Y[j]]))+table(['Upper model','A','B','Choice'],[...keys,'true'].map(k=>{let q=k==='true'?(e.preferred?[.1,.9]:[.9,.1]):r.models[k].q[i];return [k,...q.map(f),q[1]>q[0]?'B':'A']}))
$('stats').innerHTML=table(['Method','Early long','Late long','Late all endings','Late loss','Upper updates'],keys.map(k=>[k,...['early.long','late.long','late.success','late.loss'].map(z=>{let [t,x]=z.split('.');return f(DATA.rows.reduce((s,r)=>s+r[h].models[k][t][x],0)/20)}),Math.round(DATA.rows.reduce((s,r)=>s+r[h].models[k].processed,0)/20)]))
}
$('seed').onchange=examples;$('condition').onchange=examples;$('item').onchange=draw;examples()
