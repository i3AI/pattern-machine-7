const $=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',names={repeat:'Separate',repeatSigned:'Reverse',reference:'Reference · separate',referenceSigned:'Reference · reverse',oracle:'True groups · separate',oracleSigned:'True groups · reverse',flat:'Direct regression'};
$('trial').innerHTML=rows.map(r=>'<option>'+r.seed+'</option>').join('');$('trial').value='940';
function draw(){
 const r=rows.find(t=>t.seed==$('trial').value),w=$('world').value,i=$('item').value-1,[s,a]=r.examples[i],t=r[w],truth=t.truth[i]?.9:.1;
 const avg=(n,m)=>rows.reduce((v,x)=>v+x[w].stats[n].missing[m],0)/2560;
 $('stats').innerHTML='<div class="scroll"><table><tr><th>Method</th><th>Missing accuracy</th><th>Missing error</th></tr>'+Object.keys(t.stats).map(n=>'<tr><td>'+names[n]+'</td><td>'+pc(avg(n,'hits'))+'</td><td>'+avg(n,'loss').toFixed(4)+'</td></tr>').join('')+'</table></div>';
 $('demo').innerHTML='<p>Symbol '+s+' · setting '+a+' · '+(r.only[i]?'only other group observed':'own group also observed')+' · groups '+(w=='mixed'&&r.agree[i]?'agree':'disagree')+'.</p><p>First pair number '+r.initial.repeat[i]+' (reference '+r.initial.reference[i]+', true '+r.pair[i]+'). Final group '+t.code.repeat[i]+' (reference '+t.code.reference[i]+', true '+t.code.oracle[i]+'). Regression inputs '+r.features[i].map(v=>v.toFixed(2)).join(', ')+'.</p><p>Observed answers at this setting · '+t.observed[i].map(x=>x>0?'on':'off').join(', ')+'. True chance '+pc(truth)+'.</p><svg viewBox="0 0 600 270" style="width:100%">'+Object.entries(names).map(([n,l],j)=>{const p=t.stats[n].examples[i];return '<text y="'+(23+38*j)+'">'+l+'</text><rect x="240" y="'+(7+38*j)+'" width="'+265*p+'" height="19" fill="#006e6a"/><text x="515" y="'+(23+38*j)+'">'+pc(p)+'</text>'}).join('')+'<path d="M'+(240+265*truth)+' 0v265" stroke="#c54a18" stroke-width="3"/></svg>';
}
for(const id of ['trial','item','world'])$(id).onchange=draw;
draw();
