const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Shared','Global','Private','Marked','Last','Shuffled'],F=x=>x.toFixed(4),L=['Copy left','Copy right','Keep','Negate']
options('item',R.map(r=>r.seed));options('world',['48 sites','12 sites on return']);options('sample',['Tick 2','Tick 6','First tick of second arrangement','Sixth tick of second arrangement','Largest late Shared error'])
function sites(){options('site',Array.from({length:+$('world').value?12:48},(_,i)=>i+1))}
function draw(){
 const d=+$('world').value?'small':'large',e=R[+$('item').value][d].examples[+$('sample').value],j=+$('site').value,n=e.x.length
 $('demo').textContent='Tick '+e.tick+'. Left, center and right inputs at site '+(j+1)+' were '+[e.x[(j+n-1)%n],e.x[j],e.x[(j+1)%n]].map(F).join(', ')+'. The colors show which rule was active and which Shared chose. The ends touch.'
 const colors=['#008777','#d18828','#8268b7','#38629a']
 $('grid').innerHTML=[['True',e.rule],['Chosen',e.choice]].map(([k,x])=>'<p>'+k+'</p><div style="display:flex">'+x.map((l,i)=>'<span style="height:20px;flex:1;background:'+colors[l]+';outline:'+(i===j?'2px solid black':'none')+'" title="'+(i+1)+' '+L[l]+'"></span>').join('')+'</div>').join('')+'<p>'+L.map((l,i)=>'<span style="color:'+colors[i]+'">■</span> '+l).join(' · ')+'</p>'
 $('pairs').innerHTML=table(['Method','Prediction','Actual'],K.map((k,i)=>[k,F(e.pred[i][j]),F(e.target[j])]))
 const keys=['early','late','full',...(d==='large'?['edge','inside']:[])]
 $('stats').innerHTML=table(['Method',...keys],K.map((k,i)=>[k,...keys.map(b=>(R.reduce((s,r)=>s+r[d][b][i],0)/R.length).toFixed(5))]))
}
for(const id of ['item','sample','site'])$(id).onchange=draw
$('world').onchange=()=>{sites();draw()}
sites();draw()
