const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Long','Recent','Adaptive','Average','Foreign','Retrieve'],F=x=>x.toFixed(2),V=x=>x.map(v=>v===null?'?':F(v)).join(' ')
options('kind',['Returning','New']);options('seed',R.slice(0,24).map(r=>r.seed));options('visit',[1,2,3,4]);options('step',[1,128,512,1024]);$('step').value='2'
options('period',['First 512','First 128','Last 512','Full visit'])
function draw(){
 const [d,k,j,b,p]=['kind','seed','visit','step','period'].map(id=>+$(id).value)
 const e=R[24*d+k].samples[4*j+b],z=S[p]
 $('io').innerHTML='<p>Readings · '+V(e.x)+'<br>Motor command · '+V(e.a)+'<br>Next readings · '+V(e.y)+'</p>'+table(['Method','Forecast','Error'],K.map((v,i)=>[v,V(e.pred[i]),e.err[i].toFixed(4)]))
 $('bank').innerHTML=['Own','Foreign'].map((v,i)=>'<h4>'+v+'</h4>'+table(['Block ending','Forecast','Trust'],e.bank[i].map((a,l)=>[l?1024*l:'Adaptive',V(a),F(e.w[i][l]*100)+'%']))).join('')
 const fmt=x=>F(x[0])+' ['+F(x[1])+', '+F(x[2])+']'
 $('graph').innerHTML=table(['Compare with','Saving on return (%)','Saving on new (%)','Difference (points)'],K.slice(0,5).map((v,i)=>[v,...z.effects.map(a=>fmt(a[i]))]))
 $('curve').innerHTML=table(['Through move','Returning','New'],Array.from({length:8},(_,i)=>[128*(i+1),...[0,1].map(g=>{const a=R.slice(24*g,24*g+24).flatMap(r=>r.weight.map(w=>w[i])).reduce((x,y)=>x+y,0)/96;return '<meter min="0" max="1" value="'+a+'"></meter> '+F(100*a)+'%'})]))
}
for(const id of ['kind','seed','visit','step','period'])$(id).onchange=draw
draw()
