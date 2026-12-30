const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Repeat','Forward','One','Self','Broken','Flat','Shortcut','Constant'],F=x=>x.toFixed(2),V=x=>x.map(F).join(' ')
options('seed',R.map(r=>r.seed));options('sample',['Original','Changed','Restored','Largest loss']);options('phase',['Original','Changed','Restored','Late changed','Late restored','Original and restored']);$('phase').value='5'
function draw(){
 const [k,j,p]=['seed','sample','phase'].map(id=>+$(id).value)
 const e=R[k].samples[j]
 $('io').innerHTML='<p>Step '+e.t+' · reader target eight steps later '+V(e.target)+'</p>'+table(['Reader','Held input','Prediction','Error'],K.map((v,i)=>[v,V(e.msg[i]),V(e.out[i]),e.err[i].toFixed(4)]))+'<h3>Local training pairs</h3>'+table(['Path','Input time','Input','Forecast','Arrival time','Actual message'],e.examples.map((a,i)=>[['0 to 1','Lower 0 to lower 2','Self first','Self second','Broken first','Broken second','0 to 2','0 to 3'][i],a.t,V(a.x),V(a.out),a.target_t,V(a.y)]))
 $('graph').innerHTML=table(['Reader','Mean error','Repeat saving (%)','New reader error, matched late period'],K.map((v,i)=>{const [a,l,u]=S.effects[p][i],x=S.cost[p][i];return [v,'<meter min="0" max="3" value="'+x+'"></meter> '+x.toFixed(4),i?F(a)+' ['+F(l)+', '+F(u)+']':'—',p===3||p===4?S.fresh[p-3][i].toFixed(4):'—']}))
}
for(const id of ['seed','sample','phase'])$(id).onchange=draw
draw()
