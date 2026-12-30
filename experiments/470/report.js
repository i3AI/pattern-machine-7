const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Cross','Within','Once','Sparse','Tick','Frozen','Local'],S=['New C','Unrelated','Familiar A/B','Returning C'],F=x=>x.toFixed(3),vec=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('visit',['Device','Levels C','Levels A','Levels B'])
function draw(){
 const r=R[$('run').value],j=+$('visit').value,k=+$('sample').value,h=+$('pair').value
 let x,p,y,txt
 if(j){
  const s=r.probes[j-1];x=s.u[k][h+2];p=s.p.map(m=>m[k][h]);y=s.v[k][h+3]
  txt='<p>Previous three observed averages. The first two transitions select a rule.</p>'+s.u[k].slice(h,h+3).map(vec).join('<br>')
 }else{
  const a=r.dur.slice(0,k+1).reduce((s,v)=>s+v,0),i=a+h
  x=r.x[i];p=r.pred[i];y=r.y[i]
  txt='<p>Measured activity across this stretch, from left to right. Blue marks a detected change, orange a save, and gray a rejection. Black underlines the selected reading. Hover for details.</p>'+K.map((name,m)=>{
   const events=new Map(r.events.filter(e=>e[1]===m).map(e=>[e[0],e[3]]))
   return '<div style="display:grid;grid-template-columns:5em 1fr">'+name+'<div style="display:flex;gap:1px;margin:3px">'+r.flags.slice(a,a+r.dur[k+1]).map((row,b)=>{
    const save=events.get(a+b),label=save?'saved':save===false?'rejected':row[m]?'change':'continued'
    return '<span title="Reading '+(b+1)+' · '+label+'" style="flex:1;background:'+(save?'#c65623':save===false?'#848d90':row[m]?'#1967a2':'#dcece9')+';border-bottom:'+(b===h?'5px solid #192a38':'none')+'"></span>'
   }).join('')+'</div></div>'
  }).join('')
 }
 $('trace').innerHTML=txt+'<p>Input '+vec(x)+'</p>'+table(['Forecast',1,2,3,4,5,6,7,8],[...K.map((v,m)=>[v,...p[m].map(F)]),['Observed',...y.map(F)]])
}
$('sample').onchange=()=>{let j=+$('visit').value;options('pair',Array.from({length:j?6:R[$('run').value].dur[1+(+$('sample').value)]},(_,i)=>i+(j?4:1)));draw()}
$('run').onchange=$('visit').onchange=()=>{options('sample',Array.from({length:32},(_,i)=>($('visit').value==='0'?S[Math.floor(i/8)]+' · ':'')+(i+1)));$('sample').onchange()}
$('pair').onchange=draw;$('run').onchange()
const avg=(key,i)=>K.map((_,j)=>F(R.reduce((s,r)=>s+r[key][i][j],0)/R.length))
$('scores').innerHTML=table(['Window',...K],[...['C last four · early','Unrelated · early','A/B · early','C return · early','All after warmup'].map((v,i)=>[v,...avg('means',i)]),...['C','A','B'].map((v,i)=>['Levels '+v,...avg('level',i)])])
