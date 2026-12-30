const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Fixed','Unpaired','Pairs','Shuffled','Labels','Known'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('step',[4,12,20,24]);$('step').value='3';options('skill',['First old','Newest']);options('sample',['Same first case','Worst Pairs case in each world'])
function draw(){
 const j=+$('step').value,h=+$('sample').value,r=R[+$('item').value],e=r.worlds.map(w=>w.examples[4*j+2*(+$('skill').value)+h])
 $('demo').textContent='Control '+(e[0].skill+1)+'. Rotation '+3.75*e[0].t+' degrees. '+(h?'Worst cases can be different observations.':'Identical input and setting in both worlds. Compare the two target columns.')
 $('pairs').innerHTML=table(['Method','Fixed forecast','Fixed target','Changing forecast','Changing target'],K.map((k,i)=>[k,...e.flatMap(a=>[F(a.pred[i]),F(a.truth)])]))
 $('inputs').innerHTML=table(['Input','Fixed world','Changing world'],[['Sign',...e.map(a=>a.action)],['Readings',...e.map(a=>vec(a.x))],...K.map((k,i)=>[k,...e.map(a=>vec(a.codes[i]))])])
 $('stats').innerHTML=table(['Method','Fixed old','Fixed new','Changing old','Changing new'],K.map((k,i)=>[k,...[0,1,2,3].map(t=>{const a=R.reduce((s,u)=>{const z=u.worlds[t>>1].log[e[0].t-1].error[i],v=t%2?z.slice(6):z.slice(0,6);return s+v.reduce((b,c)=>b+c,0)/v.length},0)/R.length;return F(a)+(t===2?'<div style="height:7px;background:#11867e;width:'+a*65+'px"></div>':'')})]))
}
for(const id of ['item','sample','step','skill'])$(id).onchange=draw
draw()
