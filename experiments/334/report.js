const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Stack','Broken','Count','Raw','Wide','Ridge'],F=x=>x.toFixed(3),pct=x=>(100*x).toFixed(1)+'%'
options('item',R.map(r=>r.seed));options('sample',['First whole phrase','First crossing','Largest Stack error','Largest gain over Wide']);options('method',K);options('subset',['All','Whole phrases','Crossing boundaries'])
function draw(){
 const e=R[+$('item').value].examples[+$('sample').value],m=+$('method').value,wide=m>=4
 $('demo').textContent='Question '+(e.i+1)+'. '+(e.offset?'Fragment starts '+e.offset+' tick(s) into a phrase.':'Starts at a phrase boundary.')+' Lower slot '+e.slot+'. Green indicates positive readings, orange negative. The four intervening ticks are hidden. Only Wide and Ridge use the older four inputs.'
 const cell=x=>'<span style="background:rgba('+(x<0?'223,134,55':'54,165,157')+','+Math.min(1,Math.abs(x))*.66+');padding:3px">'+x.toFixed(2)+'</span>'
 const panel=(title,a,t)=>table([title,...t],Array.from({length:4},(_,i)=>[i+1,...a.map(y=>cell(y[i]))]))
 $('grid').innerHTML=panel('Input channel',e.x.slice(wide?0:4),[-7,-6,-5,-4,-3,-2,-1,'Now'].slice(wide?0:4))+panel(K[m],e.pred[m],[5,6,7,8])+panel('Actual',e.target,[5,6,7,8])
 $('pairs').innerHTML=table(['Decoded note','+5','+6','+7','+8','Error'],[...K.map((k,i)=>[k,...e.choices[i],F(e.loss[i])]),['Actual',...e.notes,'—']])
 $('weights').innerHTML=table(['Slot','Stack','Broken','Count'],e.probs[0].map((_,i)=>[i,...e.probs.map(p=>pct(p[i]))]))
 const key=['total','aligned','partial'][+$('subset').value],avg=(i,j)=>R.reduce((s,r)=>s+r[key][j][i],0)/R.length
 $('stats').innerHTML=table(['Method','Note accuracy','Error'],K.map((k,i)=>[k,pct(avg(i,1)),F(avg(i,0))]))
}
for(const id of ['item','sample','method','subset'])$(id).onchange=draw
draw()
