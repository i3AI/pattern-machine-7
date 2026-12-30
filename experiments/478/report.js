const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Bridge','Local','Frozen','Mean','Noise','Exact','Flat','Average'],C=['Bridge','Mean','Noise','Exact'],F=x=>x.toFixed(3),H=['2 readings','6 readings','11 readings'],head=['Channel',1,2,3,4,5,6,7,8]
options('run',R.map(r=>r.seed));options('lead',H)
options('window',['Learning D · early','Unrelated · early','Returning D · early','Combined D · early','First changed state','Full motion','First code','Returning code'])
options('part',['First code','Returning code','First 64 motion readings','First 64 after code','All motion'])
function draw(){
 const r=R[$('run').value],e=r.examples[$('sample').value],j=+$('lead').value
 $('trace').innerHTML='<details><summary>Second view and unrelated control</summary><p>Mixed channels '+e.x.map(F).join(', ')+'</p><p>Unrelated channels '+e.u.map(F).join(', ')+'</p></details>'+table(head,[['Primary input',...e.input.map((v,i)=>e.mask[i]?F(v):'—')],...C.map((v,k)=>[v,...e.state[k].map(F)]),['Current target',...e.actual.map(F)]])+table(head,[...K.map((v,k)=>[v,...e.pred[j][k].map(F)]),['Future target',...e.target[j].map(F)]])
}
$('sample').onchange=$('lead').onchange=draw
$('run').onchange=()=>{options('sample',R[$('run').value].examples.map(e=>(e.code?'Code':'Motion')+' · '+(e.i+1)));draw()}
$('run').onchange()
$('part').onchange=()=>{$('bars').innerHTML=table(['Model','Squared error'],C.map((v,k)=>{const m=R.reduce((s,r)=>s+r.rec[$('part').value][k],0)/R.length;return [v,F(m)+'<div style="height:9px;background:#136b66;width:'+m*75+'%"></div>']}))}
$('part').onchange()
$('window').onchange=()=>{const i=+$('window').value;$('scores').innerHTML=table(['Forecast',...K],H.map((h,j)=>[h,...K.map((_,k)=>F(R.reduce((s,r)=>s+(i<6?r.means[i]:r.code[i-6])[j][k],0)/R.length))]))}
$('window').value='3';$('window').onchange()
