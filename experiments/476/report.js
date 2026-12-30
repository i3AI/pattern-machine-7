const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Joint','Output','Measured','Frozen','Local','Full'],F=x=>x.toFixed(3),H=['2 readings','6 readings','11 readings','Next state','Current state']
options('run',R.map(r=>r.seed));options('lead',H);options('window',['Learning D · early','Unrelated · early','Returning D · early','Combined D · early','First changed state','Full scored stream'])
options('part',['First · visible','First · missing','Stable · visible','Stable · missing'])
function draw(){
 const r=R[$('run').value],k=+$('sample').value,j=+$('lead').value,t=r.I[k]
 $('trace').innerHTML='<p>Green means observed. Orange means unavailable. The upper row shows this reading and the lower row includes earlier observations within this group.</p>'+[r.mask[t],r.seen[k]].map(row=>'<div style="display:flex;gap:3px;margin-bottom:3px">'+row.map((v,i)=>'<span style="flex:1;text-align:center;color:white;background:'+(v?'#126c62':'#b14b22')+'">'+(i+1)+(v?' ✓':' ×')+'</span>').join('')+'</div>').join('')+table(['Channel',1,2,3,4,5,6,7,8],[['Input',...r.input[t].map((v,i)=>r.mask[t][i]?F(v):'—')],...K.map((v,m)=>[v,...r.pred[k][j][m].map(F)]),['Independent target',...r.target[k][j].map(F)]])
}
$('sample').onchange=$('lead').onchange=draw
$('run').onchange=()=>{options('sample',R[$('run').value].I.map(i=>i+1));draw()}
$('lead').value='4';$('run').onchange()
$('part').onchange=()=>{$('bars').innerHTML=table(['Model','Squared error'],K.map((v,k)=>{const m=R.reduce((s,r)=>s+r.strips[$('part').value][1][4][k],0)/R.length;return [v,F(m)+'<div style="height:9px;background:#136b66;width:'+m*48+'%"></div>']}))}
$('part').value='1';$('part').onchange()
$('window').onchange=()=>{$('scores').innerHTML=table(['Forecast',...K],H.map((h,j)=>[h,...K.map((_,k)=>F(R.reduce((s,r)=>s+r.means[$('window').value][j][k],0)/R.length))]))}
$('window').value='3';$('window').onchange()
