const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=['Motion','Python','A','B','Motion again','Python again','New','Forward rule','Linear','Reverse','A again','B again'],A=['Forward','Retrospective','Snapshots','Rolling','Lifetime','Zero','Reversed','Stored'],B=['Forward','Removed','Current'],F=x=>x.toFixed(3),vec=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('visit',S);options('sample',['First','Fourth','Eighth','Last']);options('pair',Array.from({length:16},(_,i)=>33+2*i))
const label=x=>x===0?'Zero':x===-1?'Rolling':'Stored '+x
function draw(){
 const r=R[$('run').value],j=+$('visit').value,e=r.examples[j*4+(+$('sample').value)],i=+$('pair').value,start=r.log.slice(0,j).reduce((a,x)=>a+x.length,0)
 const t=(names,z,y)=>table(['Source',1,2,3,4,5,6,7,8],[...names.map((v,k)=>[v,...z[k].map(F)]),['Observed',...y.map(F)]])
 const pick=r.choices[start+e.k]
 $('trace').innerHTML='<p>Measured choices by block. Green means stored before this visit, blue means stored during it, orange means Rolling and gray means Zero. Black marks block '+(e.k+1)+'.</p><div style="display:flex;height:44px">'+r.log[j].map((x,k)=>{let q=r.choices[start+k][2];return '<span title="Block '+(k+1)+' · '+label(q)+'" style="flex:1;background:'+(q===0?'#acb3be':q===-1?'#cb612d':x[12]?'#147367':'#5479b7')+';border-bottom:'+(k===e.k?'7px solid #182b36':'none')+'"></span>'}).join('')+'</div><p>Forward chose '+label(pick[2])+'. Retrospective chose '+label(pick[0][pick[4]])+'.</p><h4>Forecasts before this block</h4><p>Recent averages, oldest first. Zero initializes empty history.</p>'+e.h.map(vec).join('<br>')+t(A,e.slow,e.goal)+'<h4>Individual predictions</h4><p>Preceding reading '+vec(e.query[i].slice(1))+'</p>'+t(B,e.pred.map(z=>z[i]),e.target[i])+'<details><summary>First 16 observed pairs</summary>'+table(['Input','Output'],e.x.map((v,k)=>[vec(v),vec(e.y[k])]))+'</details>'
}
function Average(rows){return rows[0].map((_,i)=>rows.reduce((s,x)=>s+x[i],0)/rows.length)}
for(const k of ['run','visit','sample','pair'])$(k).onchange=draw
$('visit').value='10';$('sample').value='1';draw()
const stats=[10,11].flatMap(j=>[[0,3],[3,8],[-32]].map(sl=>Average(R.map(r=>Average(r.log[j].slice(...sl))))))
$('scores').innerHTML=table(['Forecast','A 1–3','A 4–8','A late','B 1–3','B 4–8','B late'],A.concat(['Hindsight'],B).map((a,i)=>[(i<9?'Average · ':'Individual · ')+a,...stats.map(s=>F(s[i]))]))
