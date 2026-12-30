const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Select','Joint','Fixed','Informed','Blind','Clean'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('world',['Probe','Motion 1','Motion 2','Motion 3']);options('sample',['Start','Switch','Middle','Return','Last','Worst Select']);options('period',['Entire phase','First eight batches','Remaining 56'])
function draw(){
 const r=R[$('item').value],e=r.examples[$('sample').value],b=e.sensors[$('world').value],c=['#12796b','#bf6835','#6966b2'],p=['score','early','late'][$('period').value]
 $('plot').innerHTML='<svg viewBox="0 0 576 46" width="100%">'+r.choice.map((a,i)=>[1,0].map((v,j)=>'<rect x="'+3*i+'" y="'+j*24+'" width="3.1" height="20" fill="'+c[a[v]]+'"/>').join('')).join('')+'<rect x="'+3*Math.floor((e.t-12288)/64)+'" width="1.5" height="46"/></svg>'
 $('info').textContent='Step '+e.t+' · chosen '+(1+e.choice[0])+' · true '+(1+e.choice[1])+' · fixed '+(1+e.choice[2])+' · probe target '+vec(e.codes[5])
 $('bridge').innerHTML=table(['Motion bank','Input','Probe forecast','Discounted error sum'],e.signals.map((x,i)=>[i+1,vec(x),vec(e.allp[i]),F(e.errors[i])]))
 $('pairs').innerHTML=table(['Path','Command','Message','Prediction','Target'],K.map((k,i)=>[k,F(e.cmd),i===4?'None':vec(e.codes[i]),F(e.pred[i]),F(e.target)]))
 $('ins').innerHTML=table(['Sensor','First input','Prediction','Reading'],b.x.map((x,i)=>[i+1,vec(x),vec(b.local[i]),vec(b.y[i])]))+table(['Sources','Predicted followers','Observed followers'],[[vec(b.z.slice(0,4)),vec(b.upper),vec(b.z.slice(4))]])
 $('stats').innerHTML=table(['Method','First','Switch','Return'],K.map((k,i)=>[k,...[0,1,2].map(j=>F(R.reduce((s,x)=>s+x[p][j][i],0)/R.length))]))
}
for(const id of ['item','sample','world','period'])$(id).onchange=draw
draw()
