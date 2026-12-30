const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['ring','stock','register','dial'],pct=x=>(100*x).toFixed(2)+'%'
options('world',W);options('item',R.map(r=>r.seed))
function draw(){
 const r=R[$('item').value][W[$('world').value]],e=$('mode').value==='0'?r.example:r.models.actions.example
 let s=table(['Question set','Independent values at each round'],Object.entries(r.models).map(([k,m])=>[k,m.trace.join(' → ')]))
 if(!e){$('demo').innerHTML=s+'<p>All two-reading events are already determined by this set of questions on this display.</p>';$('pairs').innerHTML='No conflicting pair here.';return}
 let [a,y,b,z]=e.q
 $('demo').innerHTML=s+'<p>Press '+a+', observe '+y+', then press '+b+'. How likely is reading '+z+'?</p>'+table(['Belief','Next probabilities after 0','Next probabilities after 1','Both readings','After observing '+y],[0,1].map(i=>[i?'B':'A',...e.same[i].map(v=>v.map(pct).join(' · ')),pct(e.joint[i]),'<div style="background:#9adaca;width:'+Math.max(64,200*e.conditional[i])+'px">'+pct(e.conditional[i])+'</div>']))
 $('pairs').innerHTML=table(['Configuration','Reading','Belief A','Belief B'],r.sensor.map((v,j)=>[j,v,...e.prior.map(p=>pct(p[j]))]))
}
function range(a){return Math.min(...a)===Math.max(...a)?a[0]:Math.min(...a)+'–'+Math.max(...a)}
$('stats').innerHTML=table(['System','Full belief','Actions','Observe','More than Actions'],W.map(w=>[w,R[0][w].n-1,...['actions','observe'].map(k=>range(R.map(r=>r[w].models[k].dims))),R.filter(r=>r[w].extra).length]))
for(const id of ['item','world','mode'])$(id).onchange=draw
draw()
