'use strict';
(()=>{
 const $=id=>document.getElementById(id);
 const records=JSON.parse($('records').textContent);
 const {rounds,events,seed,val}=records;
 const icon=name=>`<svg aria-hidden="true"><use href="#${name}"/></svg>`;
 const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c]);
 const names={feedback:'反馈组',random:'随机组'};
 const kind={miss:'漏检',wrong_box:'框错行',wrong_text:'数字读错',correct:'正确'};
 const version=n=>n?'N'+n:'V0';
 const first=rounds[0],last=rounds.at(-1);
 if(!last){
   for(const id of ['diagram','follow','list','switch'])$(id).hidden=true;
   $('empty').hidden=false;
   return;
 }
 // 默认从有完整前后两轮的中间节点开始，便于同时观察继承与后续使用。
 let arm='feedback',number=rounds[Math.min(1,rounds.length-1)].n,focus,filter='all',page=0;
 const perPage=10;
 const current=()=>rounds.find(r=>r.n===number);
 const selected=t=>t.arms.includes(arm);
 const error=t=>t.reported!=='correct';
 const other=()=>arm==='feedback'?'随机组':'反馈组';
 const modelName=n=>version(n)+(n?' '+names[arm]:' 冷启动');
 const modelLabel=t=>version(t.n-1)+(t.n>1?' 反馈组':'');
 const arrow=()=>`<span class="arrow">${icon('next')}</span>`;
 const tag=(word,style='')=>`<span class="tag ${style}">${esc(word)}</span>`;
 const sample=used=>events.find(t=>used?selected(t)&&error(t)&&t.verified!=='correct':t.pending);
 const example=used=>{const t=sample(used);if(t){focus=t;drawTrace()}};
 const pressed=(node,value)=>node.setAttribute('aria-pressed',String(value));

 function timeline(){
   const step=(n,total)=>`<span class="nodeLabel">${n?'第 '+n+' 轮':'冷启动'}</span>
     <span class="nodeValue"><b>${version(n)}</b><span>${total} 张</span></span>`;
   $('timeline').innerHTML=`<div class="node seed">${step(0,seed)}</div>`+rounds.map(r=>{
     const v=r.arms[arm];
     return `<span class="join"><b>+${v.added}</b>${icon('next')}</span>
       <button class="node" type="button" data-round="${r.n}" aria-pressed="${r.n===number}" aria-label="查看第 ${r.n} 轮交接">${step(r.n,v.train)}</button>`;
   }).join('');
 }
 function branch(left){
   const path=left?'M0 94H13Q22 94 22 85V44Q22 35 31 35H46 M13 94Q22 94 22 103V120Q22 129 31 129H46'
                  :'M0 35H15Q24 35 24 44V85Q24 94 33 94H46 M0 129H15Q24 129 24 120V103Q24 94 33 94';
   return `<svg class="branch" aria-hidden="true" viewBox="0 0 48 188" preserveAspectRatio="none"><path d="${path}"/>${(left?[35,129]:[94]).map(y=>`<path d="M39 ${y-5}l7 5-7 5"/>`).join('')}</svg>`;
 }
 function breakdown(row,picked,onlyOther){
   const total=row.errors;
   const categories=[['picked','本组入选',picked],['other','仅'+other()+'入选',onlyOther],['out','两组均未选',row.pending]];
   return `<p><b>${total} 张报错票</b>的去向</p>
      <div class="band" aria-hidden="true">${categories.map(([key,,count])=>`<i class="${key}" style="width:${100*count/Math.max(1,total)}%"></i>`).join('')}</div>
      <div class="legend">${categories.map(([key,name,count])=>`<button type="button" data-part="${key}" class="${key}"><i></i>${name} <b>${count}</b> 张</button>`).join('')}</div>`;
 }
 function drawRound(){
   const r=current(),v=r.arms[arm],n=r.n;
   const group=names[arm],isFeedback=arm==='feedback';
   const batch=events.filter(t=>t.n===n);
   const picked=batch.filter(t=>selected(t)&&error(t)).length;
   const onlyOther=batch.filter(t=>!selected(t)&&t.arms.length&&error(t)).length;
   const reviewed=batch.filter(t=>selected(t)&&t.verified!=='correct').length;
   const prior=v.train-v.added;
   const next=rounds.find(r=>r.n===n+1);
   $('app').dataset.group=arm;
   for(const b of document.querySelectorAll('[data-arm]'))pressed(b,b.dataset.arm===arm);
   $('pathTitle').textContent='第 '+n+' 轮 · '+modelName(n-1)+' → '+modelName(n);
   $('isolation').textContent=(v.deployed?'已部署':'仅实验试用，未上线')+' · 固定 '+val+' 张开发验证票单独保留';
   $('route').innerHTML=`
    <div class="endpoint origin"><span>上一版</span><strong>${version(n-1)}</strong><b>${prior} 张训练票</b></div>
    ${branch(true)}
    <div class="paths">
      <div class="inherit">${icon('copy')}<b>直接继承</b><span>YOLO 和 OCR 权重</span><i>+</i><span>已有 ${prior} 张训练票</span></div>
      <div class="add">
       <div class="op"><span>上版预测与用户核验</span><strong>${r.total}<small> 张新票</small></strong><p>${r.errors} 张报错 · ${r.total-r.errors} 张正确</p></div>
       ${arrow()}
       <div class="op"><span>${isFeedback?'按反馈选样':'按预抽位置选样'}</span><strong>${v.added}<small> 张入选</small></strong><p>${picked} 张报错 · ${v.added-picked} 张正确</p></div>
       ${arrow()}
       <div class="op"><span>Label Studio 复核</span><strong>${v.added}<small> 张入训</small></strong><p>使用最终框和金额</p></div>
      </div>
    </div>
    ${branch(false)}
    <div class="endpoint target"><span>本轮输出</span><strong>${version(n)}</strong><b>${v.train} 张训练票</b><small>${prior} 沿用 + ${v.added} 新增</small></div>`;
   $('breakdown').innerHTML=breakdown(r,picked,onlyOther);
   const through=next?`${version(n)} 继续为第 ${n+1} 轮的 ${next.total} 张新票做预测，并提供下一轮的初始权重。`:
     `${version(n)} 是最后一轮输出，尚未进入下一轮。`;
   const note=isFeedback?`入选的 ${picked} 张报错票${picked===reviewed?'经复核均有错误':'中，复核确认 '+reviewed+' 张有误'}。`:
     `随机位置在核验前抽定。报错统计来自${n===1?' V0 ':'反馈组'}的预测，未用于本组选样。`;
   $('caption').innerHTML=`<div>${icon('verify')}<p>${note}两组合并去重后，共复核 ${r.approved} 张。</p></div>
     <div>${icon('next')}<p>${through}</p></div>`;
   $('proof').innerHTML=`<div><span>初始权重</span><code>${esc(v.parent)}@${esc(v.parent_id)}</code></div>
     <div><span>训练后权重</span><code>${esc(v.version)}@${esc(v.id)}</code></div>
     <div><span>数据集快照</span><code>${esc(v.dataset)}</code></div>
     <p>${v.deployed?'已部署':'仅实验试用，未上线'}${v.gate.length?'。'+esc(v.gate.join('、')):''}。</p>`;
 }
 function lineage(t,n){
   if(n<t.n)return '—';
   if(!selected(t))return n===t.n?'未入选':'—';
   return n===t.n?'加入':'沿用';
 }
 function drawTrace(){
   const t=focus;
   if(!t)return;
   const joined=selected(t),primary=t.model;
   $('receiptPicker').value=t.code;
   const submitted=!!t.task;
   const actual=primary.box?(primary.amount?'读作 '+esc(primary.amount):'未读出金额'):'未检出金额';
   const text=submitted?'确认 '+esc(t.final):'未送标';
   let title='',description='';
   if(joined){
     title=version(t.n)+' 加入'+names[arm];
     const rest=rounds.filter(r=>r.n>t.n).map(r=>version(r.n));
     description=rest.length?rest.join('、')+' 继续使用这张票的同一份标注，每轮只计一次。':'已经进入本轮训练集，后续尚无新轮次。';
   }else if(submitted){
     title='仅'+other()+'入选';
     description='这张票只进入了'+other()+'，没有跨组加入'+names[arm]+'。';
   }else{
     title='两组均未入选';
     description='只保留原图、预测和反馈记录，未生成标注任务，也未加入后续训练。';
   }
   $('trace').innerHTML=`<div class="traceLane">
     <div class="event"><span>${esc(t.code)} · ${modelLabel(t)} 预测</span><b>${actual}</b></div>${arrow()}
     <div class="event"><span>用户核验</span><b>${kind[t.reported]}${t.correction&&error(t)?' · '+esc(t.correction):''}</b></div>${arrow()}
     <div class="event"><span>${submitted?'标注任务 #'+t.task:'标注状态'}</span><b>${text}</b></div>${arrow()}
     <div class="traceOutcome"><b>${title}</b><div class="marks">${rounds.map(r=>{
       const step=lineage(t,r.n);
       return tag(version(r.n)+' '+step,step==='加入'?'accent':step==='沿用'?'used':'');
     }).join('')}</div></div></div>
     <p class="traceNote">${t.verified&&t.verified!==t.reported?'对照最终标注，原预测的复核结论为“'+kind[t.verified]+'”。':''}${description}</p>`;
   for(const tr of document.querySelectorAll('[data-row]'))tr.classList.toggle('focused',tr.dataset.row===t.code);
 }

 function table(){
   const q=$('search').value.trim().toUpperCase();
   const modes={
     all:['全部候选',()=>true],
     chosen:[names[arm]+'新增',selected],
     left:['报错且两组未选',t=>t.pending],
     batch:['第 '+number+' 轮新票',t=>t.n===number]
   };
   const scope={
     picked:[names[arm]+'入选',t=>selected(t)&&error(t)],
     other:['仅'+other()+'入选',t=>!selected(t)&&t.arms.length&&error(t)],
     out:['两组未选',t=>t.pending]
   };
   if(scope[filter]){
     const [label,predicate]=scope[filter];
     modes[filter]=['第 '+number+' 轮报错 · '+label,t=>t.n===number&&predicate(t)];
   }
   const matches=events.filter(t=>modes[filter][1](t)&&t.code.toUpperCase().includes(q));
   const offset=page*perPage;
   $('filters').innerHTML=Object.entries(modes).map(([key,[label,f]])=>`<button type="button" data-filter="${key}" aria-pressed="${key===filter}">${label} <b>${events.filter(f).length}</b></button>`).join('');
   $('found').textContent=matches.length+' 张';
   $('explain').textContent=filter==='left'||filter==='out'?'这些票只有用户上报记录，没有正式标注。未自动进入下一轮。':
     '点票号查看原始反馈和复核结果。右侧各列显示这张票在'+names[arm]+'训练集中的去向。';
   $('columns').innerHTML='<tr>'+['票号','原预测版本','用户核验','复核结论','正式金额',...rounds.map(r=>version(r.n)+' '+names[arm])].map(v=>'<th>'+v+'</th>').join('')+'</tr>';
   $('rows').innerHTML=matches.slice(offset,offset+perPage).map(t=>`<tr data-row="${esc(t.code)}" class="${focus?.code===t.code?'focused':''}">
     <td><button class="number" type="button" data-code="${esc(t.code)}">${esc(t.code)}</button></td>
     <td>${modelLabel(t)}</td><td>${kind[t.reported]}</td><td>${t.verified?kind[t.verified]:'未送标'}</td><td>${esc(t.final||'—')}</td>
     ${rounds.map(r=>{
       const step=lineage(t,r.n);
       return '<td>'+tag(step,step==='加入'?'accent':step==='沿用'?'used':'')+'</td>';
     }).join('')}</tr>`).join('');
   $('noRows').hidden=!!matches.length;
   $('pages').hidden=!matches.length;
   $('range').textContent=(offset+1)+' – '+Math.min(offset+perPage,matches.length)+' / '+matches.length;
   $('prev').disabled=page===0;$('nextPage').disabled=offset+perPage>=matches.length;
 }
 function filterBy(value){
   filter=value;page=0;$('search').value='';table();
 }
 function go(id){$(id).scrollIntoView({block:'start'})}
 function refresh(){
   timeline();drawRound();drawTrace();filterBy('all');
 }
 document.addEventListener('click',e=>{
   const b=e.target.closest('button');
   if(!b||b.disabled)return;
   const d=b.dataset;
   if(d.arm){arm=d.arm;refresh();b.focus({preventScroll:true})}
   if(d.round){
     number=Number(d.round);
     for(const node of document.querySelectorAll('[data-round]'))pressed(node,node.dataset.round===d.round);
     drawRound();
     if(filter==='batch'||['picked','other','out'].includes(filter))filterBy('batch');
   }
   if(d.part){filterBy(d.part);go('list')}
   if(d.filter){filterBy(d.filter);$('filters').querySelector('[aria-pressed="true"]').focus({preventScroll:true})}
   if(d.code){focus=events.find(t=>t.code===d.code);drawTrace();go('follow')}
 });
 $('search').oninput=()=>{page=0;table()};
 $('prev').onclick=()=>{page--;table();go('list')};
 $('nextPage').onclick=()=>{page++;table();go('list')};
 $('sampleLeft').onclick=()=>example(false);
 $('sampleUsed').onclick=()=>example(true);
 $('receiptPicker').replaceChildren(...events.map(t=>new Option(t.code,t.code)));
 $('receiptPicker').onchange=e=>{focus=events.find(t=>t.code===e.target.value);drawTrace()};
 $('sampleLeft').disabled=!sample(false);
 $('sampleUsed').disabled=!sample(true);
 focus=sample(true)||events[0];
 $('source').textContent='来源为已封存的模型、数据集和人工核验记录。共 '+events.length+' 张新票，其中 '+records.pending+' 张报错票两组均未入选。固定验证票、扩展验证票和锁定测试票均不参与回流。';
 refresh();
})();
