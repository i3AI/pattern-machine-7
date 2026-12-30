const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Count','Blend','Flat','One','Fixed','Mode','Hold','Future'],F=x=>x.toFixed(3),H=[2,6,11]
options('run',R.map(r=>r.seed));options('lead',H)
function draw(){
 const r=R[$('run').value],i=+$('origin').value,j=+$('lead').value,t=r.I[i],h=H[j],n=r.dur.reduce((a,b)=>a.concat(a[a.length-1]+b),[0]).filter(k=>k>t&&k<=t+h).length
 $('trace').innerHTML='<p>Estimated probability by number of changes. Orange marks the actual count of '+n+'.</p><div style="display:flex;gap:4px">'+r.prob[i][j].slice(0,h+1).map((v,k)=>'<div style="flex:1;text-align:center;font-size:12px">'+Math.round(v*100)+'%<div style="height:90px;display:flex;align-items:end"><div style="width:100%;height:'+Math.max(2,90*v)+'px;background:'+(k===n?'#bd5427':'#136b66')+'"></div></div>'+k+'</div>').join('')+'</div>'+table(['Channel',1,2,3,4,5,6,7,8],[['Current input',...r.signal[t].map(F)],...K.map((v,k)=>[v,...r.pred[i][j][k].map(F)]),['Actual future',...r.signal[t+h].map(F)]])
}
$('origin').onchange=$('lead').onchange=draw
$('run').onchange=()=>{options('origin',R[$('run').value].I.map(i=>i+1));draw()}
$('lead').value='1';$('run').onchange()
$('scores').innerHTML=table(['Window',...K],['2 steps','6 steps','11 steps','Slowing · early','Speeding up · early'].map((v,i)=>[v,...K.map((_,k)=>i===2&&[1,2].includes(k)?'Untrained':F(R.reduce((a,r)=>a+(i<3?r.means[i]:r.early[i-3])[k],0)/R.length))]))
