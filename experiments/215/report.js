const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const keys=Object.keys(DATA.rows[0].models),f=x=>x.toFixed(4)
options('seed',DATA.rows.map(r=>r.seed));options('method',keys);$('item').value='7'
function draw(){
let r=DATA.rows[$('seed').value],i=+$('item').value,e=r.examples[i],m=r.models[keys[$('method').value]]
$('demo').innerHTML='<svg viewBox="0 0 680 84" width="100%">'+[e.truth,m.emitted[i]].map((v,l)=>'<text x="5" y="'+(28+34*l)+'">'+(l?'Emitted':'Actual')+'</text>'+v.map((hit,j)=>'<circle cx="'+(110+j*35)+'" cy="'+(22+34*l)+'" r="10" fill="'+(hit?'#00776f':'#ddd')+'"/>').join('')).join('')+'</svg>'+table(['Tick','Symbol','Auxiliary','Press','A','B','Output'],e.s.map((x,j)=>[j+1,x,e.aux[j],e.u[j]?'B':'A',...m.lower[i][j].map(f),e.Y[j]]))+table(['Upper model','A','B','Choice'],[...keys,'true'].map(k=>{let q=k==='true'?(e.preferred?[.1,.9]:[.9,.1]):r.models[k].q[i];return [k,...q.map(f),q[1]>q[0]?'B':'A']}))
$('log').innerHTML=table(['Symbols retained','Spectral gain','Rank gain'],r.ev.map((x,n)=>[[0,1,2,4,8,16,32,36][n],f(x),f(r.rv[n])]))+table(['Symbol','Spectral','Rank','Kept by Spectral','Kept by Rank','Informative'],r.gain.map((x,n)=>[n,f(r.vec[n]),f(x),r.keep.includes(n)?'Yes':'No',r.rank.includes(n)?'Yes':'No',r.known.includes(n)?'Yes':'No']).sort((a,b)=>b[2]-a[2]))
}
$('stats').innerHTML=table(['Method','Success','Ending recall','Bit accuracy','Symbols','Cue coverage'],keys.map(k=>[k,...['success','recall','correct','size','coverage'].map(x=>f(DATA.rows.reduce((s,r)=>s+r.models[k][x],0)/20))]))
function change(){options('item',DATA.rows[$('seed').value].events.map(x=>x+1));$('item').value='7';draw()}
$('seed').onchange=change;$('method').onchange=draw;$('item').onchange=draw;change()
