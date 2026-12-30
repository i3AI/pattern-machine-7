const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Both','Lower','Upper','Frozen','Local','Known','Joint'],F=x=>x.toFixed(3),H=['2 readings','6 readings','11 readings','Next state','Current state']
options('run',R.map(r=>r.seed));options('lead',H)
options('window',['Learning D · early','Unrelated · early','Returning D · early','Combined D · early','First changed state','Full scored stream'])
options('part',['First state · missing','Stable · missing'])
function draw(){
 const r=R[$('run').value],k=+$('sample').value,j=+$('lead').value
 $('trace').innerHTML=table(['Channel',1,2,3,4,5,6,7,8],[['Input',...r.input[k].map((v,i)=>r.mask[k][i]?F(v):'—')],['Seen in group',...r.seen[k].map(v=>v?'Yes':'No')],...K.map((v,m)=>[v,...r.pred[k][j][m].map(F)]),['Independent target',...r.target[k][j].map(F)]])
}
$('sample').onchange=$('lead').onchange=draw
$('run').onchange=()=>{options('sample',R[$('run').value].I.map((i,k)=>'Stretch '+(1+Math.floor(k/6))+' · '+(i+1)));draw()}
$('lead').value='4';$('run').onchange()
$('part').onchange=()=>{$('bars').innerHTML=table(['Model','Squared error'],K.map((v,k)=>{const m=R.reduce((s,r)=>s+r.strips[1+2*Number($('part').value)][4][k],0)/R.length;return [v,F(m)+'<div style="height:9px;background:#136b66;width:'+m*45+'%"></div>']}))}
$('part').onchange()
$('window').onchange=()=>{$('scores').innerHTML=table(['Forecast',...K],H.map((h,j)=>[h,...K.map((_,k)=>F(R.reduce((s,r)=>s+r.means[$('window').value][j][k],0)/R.length))]))}
$('window').value='3';$('window').onchange()
