const $=id=>document.getElementById(id),names={full:'Full state',refined:'Refined',one:'One forecast',eight:'Eight forecasts',now:'Current symbol',short:'Eight symbols',long:'Fifteen symbols'};
const rows=DATA.rows.slice(20).concat(DATA.rows.slice(0,20));
$('trial').innerHTML=rows.map((r,i)=>'<option value="'+i+'">'+(r.world==='track'?'Track gap ':'Rare words seed ')+r.seed+'</option>').join('');$('trial').value='0';
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
function draw(reset){
const d=rows[$('trial').value],n=d.examples.length;
$('item').max=n-1;if(reset)$('item').value=d.focus;
const e=d.examples[$('item').value],m=d.sizes[d.sizes.length-1],width=720/m,counts=Array.from({length:m},(_,i)=>d.examples.filter(v=>v.group===i).length);
const bit=x=>x.toString(2).padStart(5,'0');
$('demo').innerHTML='<p>'+(d.world==='track'?'Position '+e.state+' · contact history (0 ordinary, 1 green, 2 blue) ':'Endings '+d.words.map(bit).join(' and ')+' · state '+bit(e.state)+' · history ')+e.raw.join('')+' · group '+e.group+'</p><svg width="100%" viewBox="0 0 720 130">'+counts.map((v,i)=>{let h=v*90/Math.max(...counts);return '<rect x="'+(i*width+2)+'" y="'+(100-h)+'" width="'+(width-4)+'" height="'+h+'" fill="'+(i===e.group?'#ae4422':'#006e6a')+'"/><text x="'+((i+.5)*width)+'" y="118" text-anchor="middle" font-size="12">'+i+'</text>'}).join('')+'</svg><p>Group counts after each refinement · '+d.sizes.join(' → ')+'</p>'+table(['Observer',...e.forecasts.full.map((_,j)=>'Symbol '+j)],Object.entries(names).map(([k,l])=>[l,...e.forecasts[k].map(v=>v.toFixed(4))]));
$('stats').innerHTML=table(['Observer','Loss','Excess','Cases'],Object.entries(names).map(([k,l])=>[l,d.stats[k].loss.toFixed(6),Math.max(0,d.stats[k].excess).toFixed(6),d.stats[k].cases]));
}
$('trial').onchange=()=>draw(true);$('item').oninput=()=>draw(false);draw(true);
