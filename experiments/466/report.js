const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Joint','Separate','Local','Pooled','Exact'],F=x=>x.toFixed(3),vec=x=>x.map(F).join(', ')
const level=i=>['C','A','B'][Math.floor(i/48)],device=i=>i<32?'A':i<128?'C':i<192?'Unrelated':i<224?'A':'B'
options('run',R.map(r=>r.seed));options('pair',Array.from({length:16},(_,i)=>i+1))
function draw(){
 const r=R[$('run').value],e=r.examples[$('sample').value],i=e.i,a=i<256,k=+$('pair').value+35
 const rows=a?r.dev:r.levels,j=a?i:i-256
 const chart='<svg viewBox="0 0 600 114" width="100%" role="img" aria-label="Squared errors for Joint and Separate">'+[1,0].map(m=>'<polyline fill="none" stroke="'+(m?'#ce6129':'#08695c')+'" stroke-width="1.6" points="'+rows.map((x,h)=>[h*598/(rows.length-1),110-100*Math.min(1,x[m]/2)].join(',')).join(' ')+'"/>').join('')+'<path stroke="#152433" d="M'+(j*598/(rows.length-1))+' 0v112"/></svg>'
 $('trace').innerHTML='<p>Measured '+(a?'device':'level')+' error in order. Green is Joint, orange is Separate. The vertical line marks this example. Height runs from zero to two, with larger errors clipped for display.</p>'+chart+'<p>'+(a?'Device input '+vec(e.x[k])+' · learned weight '+F(r.choices[i][1][0]):'Previous observed level '+vec(e.x)+' · '+(r.old[j]?'used a rule stored before level tests':'used another forecast'))+'</p>'+table(['Forecast',1,2,3,4,5,6,7,8],[...K.map((m,h)=>[m,...(a?e.pred[h][k-34]:e.pred[h]).map(F)]),['Observed',...(a?e.y[k]:e.target).map(F)]])+(a?'<details><summary>Measured pairs and teaching prediction</summary><p>Joint prediction for the third input '+vec(e.pred[0][0])+'</p>'+table(['Stage','Input','Output'],e.x.slice(0,35).map((x,i)=>[i<32?'Initial':i===34?'Teaching':'Calibration',vec(x),vec(e.y[i])]))+'</details>':'')
}
$('run').onchange=()=>{options('sample',R[$('run').value].examples.map(e=>e.i<256?'Device '+(e.i+1)+' · '+device(e.i):'Levels '+level(e.i-256)+' · block '+((e.i-256)%48+1)));$('sample').value='14';draw()}
$('sample').onchange=$('pair').onchange=draw;$('run').onchange()
const score=(k,i,n)=>K.map((_,m)=>F(R.reduce((s,r)=>s+r[k].slice(i,i+n).reduce((a,x)=>a+x[m],0),0)/n/R.length))
$('scores').innerHTML=table(['Window',...K],[...[[0,32],[32,1],[96,32],[128,64],[192,32],[224,32]].map(([i,n])=>['Device '+device(i)+' · '+(i+1)+'–'+(i+n),...score('dev',i,n)]),...[0,48,96].flatMap(i=>[[0,1],[0,3],[3,5],[32,16]].map(([s,n])=>['Levels '+level(i)+' · '+(s+1)+'–'+(s+n),...score('levels',i+s,n)]))])
