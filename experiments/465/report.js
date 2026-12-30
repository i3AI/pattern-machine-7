const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Learned','Current','Transfer','Half','Constant','Validation','Oracle','Frozen'],S=['A','B','Unrelated','Half A','Half B'],F=x=>x.toFixed(3),vec=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('pair',Array.from({length:16},(_,i)=>i+1))
function draw(){
 const r=R[$('run').value],e=r.examples[$('sample').value],i=e.i,k=+$('pair').value
 const graph='<svg viewBox="0 0 640 126" width="100%" role="img" aria-label="Learned weights for each device">'+[0,256,384,512].map((x,j)=>'<rect x="'+x+'" y="0" width="'+(j?128:256)+'" height="100" fill="'+(j%2?'#e0eeec':'#f1eee5')+'"/><text x="'+(x+4)+'" y="118" font-size="12">'+['Practice','Unrelated','Return','Mixture'][j]+'</text>').join('')+r.weights.map((w,j)=>'<rect x="'+j+'" y="'+(100-100*w[0])+'" width="1" height="'+100*w[0]+'" fill="#117166"><title>Device '+(j+1)+' · '+F(w[0])+'</title></rect>').join('')+'<path stroke="#b6400a" stroke-width="2" d="M'+i+' 0v101"/></svg>'
 $('trace').innerHTML='<p>Measured weight of the old rule. Full height means one. Orange marks device '+(i+1)+' · '+S[r.labels[i]]+' · weight '+F(r.weights[i][0])+'.</p>'+graph+'<p>Input '+vec(e.x[k+35])+'</p>'+table(['Forecast',1,2,3,4,5,6,7,8],[...K.map((a,j)=>[a,...e.pred[j][k].map(F)]),['Observed',...e.y[k+35].map(F)]])+'<details><summary>Training pairs, teaching prediction and weights</summary><p>Four inputs to the weight learner '+vec(r.features[i])+'</p><p>Coefficients before update '+vec(r.beta[i])+'</p><p>Prediction on teaching input '+vec(e.teach)+'</p>'+table(['Purpose','Input','Output'],[32,33,34,...Array.from({length:32},(_,j)=>j)].map(j=>[j<32?'Before':j===34?'Teaching':'Calibration',vec(e.x[j]),vec(e.y[j])]))+'</details>'
}
$('run').onchange=()=>{const r=R[$('run').value],h=r.loss.slice(256,384).map(x=>x[0]-x[1]),worst=256+h.indexOf(Math.max(...h));options('sample',r.examples.map(e=>(e.i+1)+' · '+S[r.labels[e.i]]+(e.i===worst?' · largest loss vs Current':'')));draw()}
$('sample').onchange=$('pair').onchange=draw;$('run').onchange()
$('scores').innerHTML=table(['Method','Familiar','Unrelated','Interference','First 16 back','All back','Mixture'],K.map((a,i)=>[a,...R[0].means.map((_,j)=>F(R.reduce((s,r)=>s+r.means[j][i],0)/R.length))]))
