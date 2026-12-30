const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Both','First','Slow','Pool','Raw','Counts','Mean'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('stream',['Original','Shuffled']);options('item',Array.from({length:8},(_,i)=>(121+10*i)+'–'+(130+10*i)));options('range',['Near','Far'])
function draw(){
 const r=R[$('stream').value],i=+$('item').value,j=+$('range').value,e=r.examples[i],b=e.local
 const part=x=>x.slice(4*j,4*j+4).map(F)
 $('info').textContent='After '+e.t+' bytes · last eight bytes '+e.last.join(' ')+' · actual future bytes '+(j?e.far:e.near).join(' ')
 $('pairs').innerHTML=table(['Share','Letters','Digits','Whitespace','Other'],[['Actual',...part(e.target)],...K.map((k,h)=>[k,...part(e.pred[h])])])
 $('ins').innerHTML=table(['Layer','Input','Prediction','Observed'],[['First',vec(b.before),vec(b.forecast),vec(b.bits)],['Second',vec(b.previous),vec(b.upper),vec(b.message)]])
 $('raw').innerHTML=table(['Reader','Constant and standardized inputs'],K.map((k,h)=>[k,vec(e.inputs[h])]))
 const delta=(scores,h)=>100*(1-scores[h][j]/scores[6][j])
 $('stats').innerHTML=table(['Method','Group gain','Overall error','Overall gain','Magnitude'],K.map((k,h)=>{const d=delta(r.score,h);return [k,delta(r.windows[i],h).toFixed(2)+'%',r.score[h][j].toFixed(6),d.toFixed(2)+'%','<div style="height:12px;background:'+(d<0?'#bc5627':'teal')+';width:'+Math.min(100,Math.abs(d)*4)+'%"></div>']}))
}
for(const id of ['stream','item','range'])$(id).onchange=draw
draw()
