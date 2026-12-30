const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Predict','Change','Surprise','Oracle','Fixed','Random','Dense','Period'],F=x=>x.toFixed(2),V=x=>x.map(F).join(' ')
options('family',['Continuous','Digital']);options('seed',R.slice(0,24).map(r=>r.seed));options('sample',['First send after warmup','One step later','Step 12,288','Largest loss']);options('horizon',['Next eight','Steps 33 to 40']);options('portion',['After warmup','Opening 2,048'])
function draw(){
 const [f,k,j,h,p]=['family','seed','sample','horizon','portion'].map(id=>+$(id).value)
 const r=R[f*24+k],e=r.samples[j],start=Math.min(16384-128,Math.max(0,e.t-64))
 const marks=i=>{const a=i===6?Array.from({length:128},(_,j)=>start+j):r.sends[i===7?6:i].filter(t=>t>=start&&t<start+128);return '<svg width="256" height="19" viewBox="0 0 256 19">'+a.map(t=>'<rect x="'+(2*(t-start))+'" y="3" width="2" height="13" fill="#15796e"/>').join('')+'<rect x="'+2*(e.t-start)+'" width="2" height="19" fill="#be4927"/></svg>'}
 $('io').innerHTML='<p>Step '+e.t+' · previous readings '+V(e.prior)+'<br>Current readings · '+V(e.x)+'<br>Candidate · '+V(e.m)+'<br>Sender prediction · '+V(e.sender[h])+'<br>Actual future · '+V(e.y[h])+'</p>'+table(['Method','128 steps from '+start,'Sent now','Receiver input','Forecast','Error'],K.map((v,i)=>[v,marks(i),e.sent[i]?'Yes':'No',V(e.held[i]),V(e.out[i][h]),e.err[i][h].toFixed(4)]))
 const a=(p?S.early:S.mean)[f]
 $('graph').innerHTML=table(['Method','Slow rules','Fast rules','Mean sends · slow / fast'],K.map((v,i)=>[v,...a.map(b=>b[i][h].toFixed(4)),S.count[f].map(b=>b[i].toFixed(1)).join(' / ')]))
}
for(const id of ['family','seed','sample','horizon','portion'])$(id).onchange=draw
draw()
