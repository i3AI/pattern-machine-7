const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Behavior','Slot','Hold','Smooth','Shared','Direct','Shift','Marked'],F=x=>x.toFixed(4),L=['Copy left','Copy right','Keep','Negate']
options('item',R.map(r=>r.seed));options('world',['Moving','Independent']);options('sample',['First test tick','First random redraw','Largest average Behavior error']);options('site',Array.from({length:48},(_,i)=>i+1))
function draw(){
 const d=+$('world').value?'independent':'moving',a=R[+$('item').value][d],e=a.examples[+$('sample').value],j=+$('site').value
 $('demo').textContent='Tick '+e.tick+'. '+(e.redraw?'New random arrangement. ':'Regions moved. ')+'Shift copied from offset '+a.offset+' (negative means left). Site '+(j+1)+' went from '+L[e.prior[j]]+' to '+L[e.rule[j]]+'.'
 const colors=['#008777','#d18828','#8268b7','#38629a']
 $('grid').innerHTML=[['Previous rules',e.prior],['Actual rules',e.rule]].map(([k,x])=>'<p>'+k+'</p><div style="display:flex">'+x.map((l,i)=>'<span style="height:20px;flex:1;background:'+colors[l]+';outline:'+(i===j?'2px solid black':'none')+'" title="'+(i+1)+' '+L[l]+'"></span>').join('')+'</div>').join('')+'<p>'+L.map((l,i)=>'<span style="color:'+colors[i]+'">■</span> '+l).join(' · ')+'</p>'
 $('weights').innerHTML=table(['Site '+(j+1),'Left','Center','Right'],[['Input',...[e.x[(j+47)%48],e.x[j],e.x[(j+1)%48]].map(F)],['Previous weights',...e.message[j].map(F)],['Predicted weights',...e.upper[j].map(F)]])
 $('pairs').innerHTML=table(['Method','Prediction','Actual'],K.map((k,i)=>[k,F(e.pred[i][j]),F(e.target[j])]))
 const keys=['full','changed','stable','redraw']
 $('stats').innerHTML=table(['Method',...keys],K.map((k,i)=>[k,...keys.map(b=>(R.reduce((s,r)=>s+r[d][b][i],0)/R.length).toFixed(5))]))
}
for(const id of ['item','world','sample','site'])$(id).onchange=draw
draw()
