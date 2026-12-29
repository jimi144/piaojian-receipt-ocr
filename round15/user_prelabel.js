'use strict';

// 本页的勾选仅决定哪些票要做对比，送标名单仍在「挑选回流」中单独确认。
export function prelabelPanel({$,node,api,path,say,lock,update,switchTo,paint,drawCrop,showZoom,
                               editable,isError,types,states,focusTicket,stopped,beginBatch}){
  let tag='',models=[],rows=[],active='',image=null,overlay=null,loadId=0;
  let selected=new Set(),known=new Set();
  const failures=new Map();
  const select=$('plModel');
  const title=id=>models.find(m=>m.id===id)?.title||id;
  const value=p=>!p?'未生成':p.amount||(p.lines.length?'读数无效':'未检出');
  const prediction=r=>select.value===tag?r.prediction:r.candidates[select.value]?.prediction;
  const source=r=>r.prelabel_model===tag?'试用模型':title(r.prelabel_model);
  const picked=()=>rows.filter(r=>selected.has(r.key));
  const missing=()=>picked().filter(r=>!prediction(r));
  const applicable=()=>picked().filter(r=>editable(r)&&r.prelabel_model!==select.value&&
    (select.value===tag||prediction(r)?.lines.length));
  function render(info,model,catalog,preferred){
    models=catalog.choices;
    rows=info.rows;
    const changed=tag!==model;
    if(changed){
      tag=model;active='';known.clear();selected.clear();failures.clear();
    }
    // 刷新后优先展示最近生成的候选，不会因此改动实际送标来源。
    const recent=rows.flatMap(r=>Object.values(r.candidates)).reduce(
      (latest,c)=>!latest||c.created>latest.created?c:latest,null);
    const prev=changed?(recent?.model||tag):select.value;
    select.replaceChildren(...Array.from($('model').children,el=>el.cloneNode(true)));
    select.value=models.some(m=>m.id===prev)?prev:tag;
    const fresh=rows.filter(r=>!known.has(r.key));
    if(fresh.length){
      const pending=fresh.filter(editable);
      selected=new Set((pending.length?pending:fresh).map(r=>r.key));
      active=(pending[0]||fresh[0]).key;
    }
    known=new Set(rows.map(r=>r.key));
    selected=new Set([...selected].filter(k=>known.has(k)));
    if(known.has(preferred))active=preferred;
    if(!known.has(active))active=rows[0]?.key;
    const parent=tag.replace(/^fp16-/,'');
    $('plParent').textContent=title(parent)+(parent!==tag?'（原精度权重）':'');
    $('plEmpty').hidden=!!rows.length;
    $('plBody').hidden=!rows.length;
    $('plNext').disabled=!rows.length;
    $('plNext').textContent=info.stats.checked?'下一步 · 挑选回流 →':'去逐张核验 →';
    $('plNext').onclick=()=>{say();switchTo(info.stats.checked?'return':'check')};
    const free=rows.filter(editable).length;
    $('plLocked').hidden=free===rows.length;
    $('plLocked').textContent=free?'已送标的 '+(rows.length-free)+' 张只能对比，送标来源已锁定。':
      '这 '+rows.length+' 张均已送标，只能对比。想更换预标注来源，请上传新票或切换到有未送标小票的试用模型。';
    $('plPending').disabled=!free;
    $('plErrors').disabled=!rows.some(r=>isError(r)&&editable(r));
    rebuild();
  }
  function counts(){
    const count=selected.size,original=select.value===tag;
    const todo=missing().length,canApply=applicable().length;
    const noBox=picked().filter(r=>prediction(r)?.lines.length===0).length;
    $('plAll').checked=count>0&&count===rows.length;
    $('plAll').indeterminate=count>0&&count<rows.length;
    $('plAll').disabled=!rows.length;
    $('plCount').textContent='已选 '+count+' / '+rows.length+' 张';
    $('plRun').disabled=!todo;
    $('plRun').textContent=original?'已有原预测':!count?'生成预标注':todo?'生成预标注（'+todo+'）':'已生成预标注';
    $('plRun').classList.toggle('primary',!!todo);
    $('plUse').textContent=count&&!picked().some(editable)?'已锁定 · 仅对比':
      (original?'恢复默认':'采用预标注')+'（'+canApply+'）';
    $('plUse').disabled=!canApply;
    $('plUse').classList.toggle('primary',!!canApply&&!todo);
    $('plHint').textContent=!rows.length?'上传后可以为同一张小票试用不同的预标注模型。':
      !count?'勾选要比较的小票。':original?'默认沿用试用模型的框，金额优先用你填写的更正值。可切换其他模型进行对比。':
      '已选小票中有 '+(count-todo)+' 张已生成候选。'+(noBox?'其中 '+noBox+' 张未检出框，保留当前来源。':'')+
      (canApply?'点击「采用预标注」后，才会更换这 '+canApply+' 张的送标来源。':
        todo?'生成后可核对框和金额。':'送标来源见下表。');
  }
  function rebuild(){
    const frag=document.createDocumentFragment();
    for(const r of rows){
      const tr=node('tr'),check=node('input'),name=node('button',r.name,'link');
      const td=(text,cls)=>{const cell=node('td',text,cls);tr.append(cell);return cell};
      check.type='checkbox';check.checked=selected.has(r.key);
      check.setAttribute('aria-label','对比 '+r.name);
      check.onchange=()=>{if(check.checked)selected.add(r.key);else selected.delete(r.key);counts()};
      td().append(check);
      name.title='查看票面 · '+r.name;
      name.onclick=()=>{active=r.key;preview()};
      name.setAttribute('aria-pressed',String(active===r.key));
      name.dataset.ticket=r.key;
      td().append(name,node('small',types[r.kind]||'待核验',isError(r)?'utState bad':''));
      td(value(r.prediction));
      const err=failures.get(r.key);
      const candidate=td(err?'生成失败':value(prediction(r)),err?'utState bad':'');
      if(err)candidate.append(node('small',err));
      const cell=td(source(r),r.prelabel_model===tag?'':'utState good');
      cell.title=title(r.prelabel_model);
      if(!editable(r))cell.append(node('small',states[r.state]+' · 已锁定'));
      frag.append(tr);
    }
    $('plList').replaceChildren(frag);
    counts();preview();
  }
  function preview(){
    const r=rows.find(r=>r.key===active);
    const seq=++loadId;
    image=overlay=null;
    if(!r)return;
    for(const b of $('plList').querySelectorAll('button'))b.setAttribute('aria-pressed',String(b.dataset.ticket===active));
    const p=prediction(r);
    const box=select.value===tag?null:p?.lines[0]?.box;
    $('plName').textContent=r.name;
    $('plName').title=r.name;
    const notes=[];
    if(r.kind)notes.push('用户核验 · '+types[r.kind]);
    if(r.correction)notes.push('用户更正 '+r.correction);
    if(r.label.amount)notes.push('正式复核 '+r.label.amount);
    $('plReview').hidden=!notes.length;
    $('plReview').textContent=notes.join('　');
    $('plBaseAmount').textContent=value(r.prediction);
    $('plNewAmount').textContent=value(p);
    $('plNewSource').textContent=title(select.value);
    $('plOriginal').textContent=title(tag);
    $('plCandidateLegend').hidden=!box;
    $('plVerify').textContent=editable(r)?'去核验':'查看核验';
    $('plVerify').onclick=()=>focusTicket(r.key);
    $('plPhoto').hidden=$('plCrop').hidden=$('plNewCrop').hidden=true;
    $('plStatus').hidden=false;$('plStatus').textContent='载入票面…';
    const im=new Image();
    im.onload=()=>{
      if(seq!==loadId)return;
      image=im;
      // 对比只叠加模型输出，正式人工标注仍在核验页独立展示。
      overlay={name:r.name,prediction:r.prediction,label:{box}};
      paint($('plPhoto'),im,overlay,2100);
      drawCrop(im,r.prediction.lines[0]?.box,$('plCrop'));
      drawCrop(im,p?.lines[0]?.box,$('plNewCrop'));
      $('plPhoto').hidden=false;$('plStatus').hidden=true;
    };
    im.onerror=()=>{if(seq===loadId)$('plStatus').textContent='无法载入原图，请刷新重试。'};
    im.src=path('/photo/'+r.key);
  }
  $('plPicture').onclick=()=>showZoom(image,overlay);
  select.onchange=()=>{failures.clear();say();rebuild()};
  function pick(fn){
    selected=new Set(rows.filter(fn).map(r=>r.key));
    if(selected.size&&!selected.has(active))active=selected.values().next().value;
    rebuild();
  }
  $('plAll').onchange=()=>pick(()=>$('plAll').checked);
  $('plPending').onclick=()=>pick(editable);
  $('plErrors').onclick=()=>pick(r=>isError(r)&&editable(r));
  $('plRun').onclick=async()=>{
    const todo=missing(),model=select.value;
    if(!todo.length)return;
    if(todo.length>500)return say('一次最多生成 500 张，请分批勾选。',true);
    say();lock('准备生成预标注…');beginBatch(todo.length);
    let done=0,failed=0;
    try{
      for(const r of todo){
        if(stopped())break;
        $('action').textContent=title(model)+' · 预标注 '+(done+failed+1)+' / '+todo.length+' · '+r.name;
        try{
          const result=await api(path('/prelabel'),{key:r.key,model});
          r.candidates[model]=result.candidate;
          failures.delete(r.key);done++;
        }catch(e){failures.set(r.key,e.message);failed++}
      }
      active=todo.find(r=>prediction(r)?.lines.length)?.key||todo[0].key;
      rebuild();
      say((stopped()?'已停止。':'')+'生成 '+done+' 张预标注。'+(failed?failed+' 张失败，原因见表格。':'')+
        (applicable().length?'请核对框和金额，再点击「采用预标注」。':'送标来源保持不变。'),!!failed);
    }finally{$('stop').hidden=true;lock()}
  };
  $('plUse').onclick=async()=>{
    const list=applicable(),model=select.value;
    if(!list.length)return;
    const items=list.map(r=>({key:r.key,revision:r.revision,id:r.candidates[model]?.id}));
    lock('正在保存预标注来源…');say();
    try{
      const result=await api(path('/choose-prelabel'),{model,items});
      update(await api(path()));
      say(result.count+' 张已'+(model===tag?'恢复默认送标方式':'采用「'+title(model)+'」的预标注')+
        '。'+(list.some(r=>!r.kind)?'未核验的票请先核验。':'')+'在「挑选回流」中确认送标。');
    }catch(e){
      try{update(await api(path()))}catch{}
      say(e.message,true);
    }finally{lock()}
  };
  return {render};
}
