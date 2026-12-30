const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Live','Frozen','Local','Fixed','Told','Hold'],F=x=>x.toFixed(3),H=['2 readings','6 readings','11 readings','Next state']
options('run',R.map(r=>r.seed));options('lead',H);options('window',['Learning D · early','Unrelated · early','Returning D · early','Combined D · early','First changed state','Full scored stream'])
function draw(){
 const r=R[$('run').value],k=+$('sample').value,j=+$('lead').value,t=r.I[k],u=r.future[k][j],starts=new Set(r.d.reduce((a,b)=>a.concat(a[a.length-1]+b),[0])),flags=new Set(r.flags)
 let strip=''
 for(let i=t-7;i<=Math.min(t+12,r.signal.length-1);i++){
  strip+='<span title="Reading '+(i+1)+'" style="flex:1;height:42px;background:'+(flags.has(i)?'#168175':'#e0ecea')+';border-top:6px solid '+(starts.has(i)?'#1b2d46':'transparent')+';border-bottom:7px solid '+(i===t?'#1b2d46':i===u?'#c85624':'transparent')+'"></span>'
 }
 $('trace').innerHTML='<p>Reading '+(t+1)+' to '+(u+1)+'. Dark marks above show true state starts. Green bars show detected starts. The dark underline marks now and orange marks the target.</p><div style="display:flex;gap:2px">'+strip+'</div>'+table(['Channel',1,2,3,4,5,6,7,8],[['Current',...r.signal[t].map(F)],...K.map((v,m)=>[v,...r.pred[k][j][m].map(F)]),['Observed',...r.signal[u].map(F)]])
}
$('sample').onchange=$('lead').onchange=draw
$('run').onchange=()=>{options('sample',R[$('run').value].I.map(i=>i+1));draw()}
$('run').onchange()
$('window').onchange=()=>{$('scores').innerHTML=table(['Forecast',...K],H.map((h,j)=>[h,...K.map((_,k)=>F(R.reduce((s,r)=>s+r.means[$('window').value][j][k],0)/R.length))]))}
$('window').value='3';$('window').onchange()
