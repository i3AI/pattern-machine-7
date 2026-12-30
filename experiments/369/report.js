const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Selected','Average','Rolling','Known'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', '),avg=f=>R.reduce((s,r)=>s+f(r),0)/R.length,names=[['Flight · next','Flight · landing'],['Sound · A','Sound · B'],['Panel · A','Panel · B']]
options('item',R.map(r=>r.seed));options('visit',Array.from({length:24},(_,i)=>i+1));options('sample',[1,9,17,33,128]);$('visit').value='1'
function draw(){
 const r=R[+$('item').value],i=+$('visit').value,e=r.examples[5*i+(+$('sample').value)],l=r.log[e.t],d=l[0]
 $('demo').textContent='Actual question '+names[d][l[1]]+'. Chosen reader '+names[d][l[2]]+'. Target ['+vec(e.truth)+'].'
 $('strip').innerHTML=r.log.slice(i*128,i*128+128).map((v,j)=>'<span title="Tick '+(j+1)+'" style="display:inline-block;width:.73%;height:'+(j===e.t%128?34:18)+'px;background:'+(v[1]===v[2]?'#146a60':'#b84a10')+'"></span>').join('')
 $('pairs').innerHTML=table(['Method','Prediction','Correct answer','Squared error'],K.map((k,j)=>[k,vec(e.pred[j]),vec(e.truth),F(e.loss[j])]))
 $('inputs').innerHTML=table(['Input or reader','Values'],[['Sensor',vec(e.x)],['Second port',vec(e.other)],['Action',vec(e.action)],...e.candidates.map((x,j)=>[names[d][j],vec(x)])])
 $('stats').innerHTML=table(['Ticks','Correct reader',...K],['1–8','9–32','33–128'].map((k,j)=>[k,(100*avg(z=>z.stats[d][j][0])).toFixed(2)+'%',...K.map((v,h)=>F(avg(z=>z.stats[d][j][1+h])))]))
}
for(const id of ['item','sample','visit'])$(id).onchange=draw
draw()
