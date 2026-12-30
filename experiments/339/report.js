const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Repeat','Single','Flat','Variance','Pool','Formula'],T=['16 ticks ago','Now','16 ticks ahead'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('period',['Original motion','Changed motion']);options('sample',['First','Largest Repeat future error','Largest gain over Single']);options('model',K)
function draw(){
 const v=+$('period').value,e=R[+$('item').value].examples[3*v+(+$('sample').value)],m=+$('model').value
 $('demo').textContent='Tick '+(e.t+1)+'. '+K[m]+' in orange and actual angle in teal. Each ring shows one unit of distance from the center. The arrows show predicted coordinates without forcing them onto the circle.'
 $('rings').innerHTML='<svg viewBox="0 0 600 215" width="100%" role="img" aria-label="Actual and predicted positions at three times">'+T.map((t,j)=>{
 const a=[e.actual[j],e.pred[m][j]],r=65/Math.max(1,...a.map(p=>Math.hypot(...p)))
 return '<g transform="translate('+(100+200*j)+' 94)"><circle r="'+r+'" fill="none" stroke="#a5b8bb"/><path d="M-70 0H70 M0 -70V70" stroke="#93a8ad" stroke-opacity=".4"/>'+a.map(([x,y],i)=>'<g transform="rotate('+(-Math.atan2(y,x)*180/Math.PI)+')" stroke="'+(i?'#cf661b':'#008478')+'" fill="'+(i?'#cf661b':'#008478')+'"><path stroke-width="'+(i?2:4)+'" d="M0 0H'+r*Math.hypot(x,y)+'"/><path transform="translate('+r*Math.hypot(x,y)+' 0)" d="M0 0L-8 -4V4Z"/></g>').join('')+'<text y="97" text-anchor="middle" fill="#365867">'+t+'</text></g>'}).join('')+'</svg>'
 $('pairs').innerHTML=table(['Time','Predicted point','Actual point','Error'],T.map((t,j)=>[t,vec(e.pred[m][j]),vec(e.actual[j]),F(e.loss[m][j])]))
 $('details').innerHTML=table(['Computation','Values'],[['Eight readings',vec(e.x)],['Running average',vec(e.pool)],['Lower Repeat code',vec(e.mid)],['Lower Variance code',vec(e.pc)],...K.map((k,i)=>[k+' final code',vec(e.states[i])]),['Lower decoded pairs',vec(e.lower)],['True pairs',vec(e.pair)],['Prior state predicted backward',vec(e.reverse)],['Actual prior state',vec(e.before)],['Next state predicted forward',vec(e.forward)],['Next from upper alone',vec(e.simple)],['Next with discarded details',vec(e.rich)],['Actual next state',vec(e.after)]])
 const avg=f=>R.reduce((s,r)=>s+f(r.periods[v]),0)/R.length
 $('stats').innerHTML=table(['Method',...T],K.map((k,i)=>[k,...T.map((_,j)=>F(avg(p=>p.error[i][j])))]))
 $('rates').innerHTML=table(['Representation','Relative step','Relative size'],['Sensor readings','First unit','Second unit'].map((k,i)=>{const x=avg(p=>p.change[i]);return [k,F(x),'<div style="width:160px"><div style="height:10px;background:#008478;width:'+x*100+'px"></div></div>']}))
}
for(const id of ['item','period','sample','model'])$(id).onchange=draw
draw()
