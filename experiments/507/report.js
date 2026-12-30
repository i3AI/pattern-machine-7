const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Predict','Change','Fixed','Random'],M=['Sparse','Hold','Mean','DenseLabel'],F=x=>x.toFixed(2),V=x=>x.map(F).join(' ')
options('family',['Continuous','Digital']);options('seed',R.slice(0,24).map(r=>r.seed));options('sample',['First Predict update after warmup','One step later','Step 12,288','Largest loss']);options('horizon',['Next 12','Steps 33 to 44']);options('rate',['Slow','Fast']);options('portion',['After warmup','First 2,048'])
function draw(){
 const [f,k,j,h,q,p]=['family','seed','sample','horizon','rate','portion'].map(id=>+$(id).value)
 const r=R[f*24+k],e=r.samples[j]
 $('io').innerHTML='<p>Step '+e.t+' · sender summary '+V(e.sender)+'<br>Actual future · '+V(e.target[h])+'</p>'+table(['Schedule','Last arrival','Receiver input'],K.map((v,i)=>[v,e.last[i],V(e.out[i][h][1])]))+table(['Schedule','Learner','Forecast','Error'],K.flatMap((v,i)=>M.map((m,l)=>[v,m,V(e.out[i][h][l]),e.err[i][h][l].toFixed(4)])))
 const a=(p?S.early:S.cost)[f][q]
 $('graph').innerHTML=table(['Schedule',...M],K.map((v,i)=>[v,...a[i][h].map(x=>'<meter min="0" max="1.5" value="'+x+'"></meter> '+x.toFixed(4))]))+'<h3>Was an answer received? · entire run at this horizon</h3>'+table(['Schedule','Sparse error, all eligible','Sparse error, answers received'],K.map((v,i)=>[v,...S.diag[f][i][h].slice(0,2).map(x=>x.toFixed(4))]))
}
for(const id of ['family','seed','sample','horizon','rate','portion'])$(id).onchange=draw
draw()
