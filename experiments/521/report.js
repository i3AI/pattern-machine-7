const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const K=['Learned','Single','Whole','Random','Known','Recent'],F=x=>x.toFixed(3),V=a=>a.map(F).join(' ')
options('kind',['Motion','Binary']);options('width',['4 pairs','8 pairs']);options('amount',['12 visits','48 visits']);options('seed',DATA.rows.slice(0,16).map(r=>'World '+r.seed));options('sample',['New combination','Return','Setback']);options('phase',['First eight','New 8–31','Full new','Return 8–31','Full return'])
for(const id of ['width','amount','phase'])$(id).value='1'
function draw(){
const b=2*Number($('kind').value)+Number($('width').value),a=Number($('amount').value),r=DATA.rows[16*b+Number($('seed').value)],s=DATA.stats[2*b+a],e=r.sections[a].samples[$('sample').value],p=$('phase').value
$('io').innerHTML='<p>Step '+e.i+' · previous reading '+V(e.x)+'</p>'+table(['Model','Prediction','Actual'],K.map((k,i)=>[k,V(e.out[i]),V(e.target)]))+table(['Sensor','Learned partner','True partner','Learned maps','Whole maps'],r.known.map((v,i)=>[i,e.link[i],v,...[0,2].map(j=>e.slots[j].map(u=>u[i]).join(', '))]))+'<details><summary>Evidence for selection</summary>'+table(['Time','Reading'],e.history.map((v,i)=>[e.t-8+i,V(v)]))+'</details>'
const max=Math.max(...s.cost[p])
$('stats').innerHTML='<p>Correct partners '+F(100*s.hit[p])+'%</p>'+table(['Model','Error','Saved %','95% interval','Wins /16','Worst','World'],K.map((k,j)=>{let [m,l,h,n,w,u]=s.effects[p][j],v=s.cost[p][j];return [k,'<meter max="'+max+'" value="'+v+'"></meter> '+F(v),...(j?[F(m),F(l)+' to '+F(h),n,F(w),u]:['base','—','—','—','—'])]}))
}
for(const id of ['kind','width','amount','seed','sample','phase'])$(id).onchange=draw
draw()
