const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Span','Recent','Reversed','Sample','Key','Direct','Bag'],F=x=>x.toFixed(3),pct=x=>(100*x).toFixed(1)+'%'
options('item',R.map(r=>r.seed));options('sample',['First stable','Largest Span future error','Largest improvement over Recent','First switch']);options('method',K);options('swap',['Original','Reversed']);options('subset',['All','Uninterrupted','Switch'])
function draw(){
 const e=R[+$('item').value].examples[+$('sample').value],m=+$('method').value,swap=+$('swap').value
 const where=i=>'route '+(1+Math.floor(i/8))+', position '+(1+i%8)
 $('demo').textContent='Tick '+(e.t+1)+'. '+(e.stable?'Uninterrupted.':'Contains a route change.')+' Actual '+where(e.label)+'. '+(m<5?'Best match maps to '+where(e.phase[m])+'. ':'')+'Each row is one sensor. Green means positive, orange negative. The two missing earlier readings stay hidden during prediction.'
 const tags=['−4','−3','−2','−1','Now','+1','+2','+3','+4'],a=e.input,p=e.pred[m],y=e.actual,b=swap?[y[1],y[0]]:y
 const q=[m===1?null:m===2?a[1]:a[0],p[0],p[1],m===2?a[0]:a[1],a[2],...p.slice(2)]
 const actual=[a[0],b[0],b[1],a[1],a[2],...y.slice(2)]
 const cell=x=>'<span style="padding:3px;background:rgba('+(x<0?'223,134,55':'54,165,157')+','+Math.min(1,Math.abs(x))*.74+')">'+x.toFixed(2)+'</span>'
 const panel=(title,cols)=>table([title,...tags],Array.from({length:8},(_,i)=>[i+1,...cols.map(c=>c?cell(c[i]):'—')]))
 $('interval').innerHTML=panel(m===6?'Bag uses mean of clues':'Clues + predictions',q)+panel('Record',actual)
 $('comparison').textContent='Error across both earlier stops for the selected record '+F((swap?e.swapped:e.normal)[m])+'. Other record '+F((swap?e.normal:e.swapped)[m])+'. Lower fits better. Changing the record never changes the prediction.'
 $('pairs').innerHTML=table(['Method','Time',1,2,3,4,5,6,7,8],K.flatMap((k,i)=>e.pred[i].map((v,j)=>[k,['−3','−2','+1','+2','+3','+4'][j],...v.map(cell)])))
 const key=['loss','stable','switch'][+$('subset').value],avg=f=>R.reduce((s,r)=>s+f(r),0)/R.length
 $('stats').innerHTML=table(['Method','Past','Future','Route and position','Order test'],K.map((k,i)=>[k,F(avg(r=>r[key][i][0])),F(avg(r=>r[key][i][1])),i<5?pct(avg(r=>r.phase[i])):'—',pct(avg(r=>r.detect[i]))]))
}
for(const id of ['item','sample','method','swap','subset'])$(id).onchange=draw
draw()
