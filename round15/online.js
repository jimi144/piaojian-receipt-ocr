'use strict';
// 在线识别由服务器分流。用户试用版本及页面上的候选选择都不会覆盖这个决定。
const $ = id => document.getElementById(id);
const all = selector => Array.from(document.querySelectorAll(selector));
const el = (name, text, cls) => {
  const out = document.createElement(name);
  if (text != null) out.textContent = text;
  if (cls) out.className = cls;
  return out;
};
const fmt = (v, digits=2) => Number(v).toFixed(digits);
const mb = v => fmt(v / 1000000);
const testUrl = tag => '/user-test?model='+encodeURIComponent(tag);
const getVersion = id => state?.versions.find(v => v.id === id);
const currentPick = () => getVersion($('candidate').value);
const errors = {miss:'漏检金额',wrong_box:'框错行',wrong_text:'数字读错',correct:'正确'};
const page = '/api/online/';
// 备用公开票只提供图片，不把参考标签交给识别器，也不自动送标。
const demoCodes=['N1-B03','N2-B01','N1-B01','N3-B02','N1-B02','N3-B01','N2-B02','N2-B03','N3-B03'];
let state, last, currentImage, choice='', busy=false, zoom=1, demoIndex=-1;
const activeLabel = event => '#'+event.id+' · '+event.primary.title+
  (event.fallback ? ' '+event.share+'% / '+event.fallback.title+' '+(100-event.share)+'%' : ' · 全量');
async function api(path, data) {
  const options={cache:'no-store'};
  if (data !== undefined) {
    const file = data instanceof File;
    options.method='POST';
    options.headers={'X-Receipt-Copy':'1','Content-Type':file ? (/\.png$/i.test(data.name)?'image/png':'image/jpeg') : 'application/json'};
    if (file) options.headers['X-Ticket-Name']=encodeURIComponent(data.name);
    options.body = file ? data : JSON.stringify(data);
  }
  let response;
  try { response=await fetch(page+path,options); }
  catch { throw new Error('本机服务未连接，请确认工作台正在运行。'); }
  const result=await response.json().catch(()=>null);
  if (!response.ok || !result) throw new Error(typeof result?.detail==='string' ? result.detail : '操作未完成，请刷新记录后重试。');
  return result;
}
function note(message='',bad=false,where='mainMessage') {
  const box=$(where);
  box.hidden=!message;
  box.textContent=message;
  box.classList.toggle('bad',bad);
  box.setAttribute('role',bad?'alert':'status');
}
function enable() {
  for (const id of ['manageBtn','demoBtn','uploadBtn','paperArea','pendingBtn','readTask','retryBtn','answer'])
    $(id).disabled=busy||!state;
  for (const id of ['refreshVersions','candidate','validate','share']) $(id).disabled=busy;
  $('manager').querySelector('[data-close]').disabled=busy;
  if (!state) return;
  const now=state.current, v=currentPick();
  $('rollback').disabled=busy||now.rollback==null;
  $('publish').disabled=busy||!v?.eligible||(now.share===100&&now.primary.tag===v.id);
  $('share').disabled=busy||now.share!==100||!v?.eligible||$('publish').disabled;
  const pred=last?.row.prediction, framed=!!pred?.lines?.length;
  for (const b of all('[data-result]')) {
    const kind=b.dataset.result;
    b.disabled=busy||!pred||(kind==='miss' ? framed : !framed)||(kind==='correct'&&!pred?.amount);
  }
  $('reportBtn').disabled=busy||!choice;
}
async function run(message,action,manage=false) {
  if (busy) return;
  const target=manage?'manageMessage':'mainMessage';
  busy=true;
  enable();
  note(message,false,target);
  if (manage) $('managerBody').scrollTop=0;
  try {
    const feedback=await action();
    note(feedback?.text,!!feedback?.bad,target);
  } catch (err) {
    note(err.message,true,target);
  } finally {
    busy=false;
    enable();
  }
}
function drawQueue(q) {
  state.pending=q;
  $('pendingCount').textContent=q.pending;
  $('pendingCount').classList.toggle('hasQueue',q.pending>0);
  $('pendingMessage').textContent='待标注 '+q.waiting+' 张 · 需修改 '+q.invalid+' 张 · 送标待重试 '+q.retry+' 张 · 已复核 '+q.ready+' 张';
  const list=$('pendingGroups');
  list.replaceChildren();
  for (const [id,n] of Object.entries(q.by_model)) {
    const link=el('a',getVersion(id)?.title||id);
    link.href=testUrl(id)+'#return';
    link.append(el('span',n+' 张 ›'));
    list.append(link);
  }
  if (!q.pending) list.append(el('p','目前没有待处理的票。'));
}
function renderCompare(v) {
  const name = v.origin || v.id, data = state.comparisons[name];
  $('benchTable').hidden=$('resultsLinks').hidden=$('benefit').hidden=!data;
  $('validate').hidden=!!data;
  if (!data) {
    $('benchNote').textContent='用固定的 6 张开发验证票做原版与 FP16 对比。验收期间需要独占显卡，完成后可查看结果并决定是否部署。';
    return;
  }
  const {full:f,half:h} = data;
  for (const ext of ['csv','json']) $(ext+'Bench').href=page+'benchmark/'+encodeURIComponent(name)+'/'+ext;
  $('benchNote').textContent=data.device+' · '+f.n+' 张开发验证票，每版每张计时 '+data.repeats+' 次。整票耗时包含检测和按框读数，OCR 单测使用人工框。';
  $('benchRows').replaceChildren();
  for (const [label,m] of [['原版',f],['OCR FP16',h]]) {
    const row=el('tr');
    for (const text of [label,mb(m.bytes),fmt(m.p50)+' / '+fmt(m.p95),fmt(m.crop_p50)+' / '+fmt(m.crop_p95),
                         m.exact+'/'+m.n,m.joint+'/'+m.n]) row.append(el('td',text));
    $('benchRows').append(row);
  }
  const change = h.p50-f.p50;
  $('benefit').textContent='检测权重不变，OCR 从 '+mb(f.ocr_bytes)+' 缩到 '+mb(h.ocr_bytes)+' MB。整套减少 '+
    fmt((1-h.bytes/f.bytes)*100,1)+'%，整票中位耗时'+(Math.abs(change)<.005?'持平':(change>0?'增加 ':'减少 ')+fmt(Math.abs(change))+' ms')+
    '。两版金额输出一致 '+data.same_amounts+'/'+f.n+' 张（含共同漏检）。联合正确要求金额和位置都对。';
}
function showCandidate() {
  const v=currentPick();
  if (!v) return;
  const m=v.metrics, policy=state.policy, now=state.current;
  $('tryLink').href=testUrl(v.id);
  $('gateTitle').textContent='准入检查 · '+(v.eligible?'通过':m?'未通过':'待验收');
  const cards=$('gates');
  cards.replaceChildren();
  if (m) {
    const need=Math.ceil(m.n*policy.min_joint_accuracy);
    for (const [label,value,goal,pass] of [
      ['mAP@0.5',fmt(m.map50,4),'≥ '+policy.min_map50,m.map50>=policy.min_map50],
      ['联合正确',m.joint+'/'+m.n,'≥ '+need+' 张',m.joint>=need],
      ['框错行',m.location+' 张','≤ '+policy.max_wrong_locations+' 张',m.location<=policy.max_wrong_locations],
      ['OCR P95',fmt(m.crop_p95,4),'≤ '+policy.max_ocr_p95_ms+' ms',m.crop_p95<=policy.max_ocr_p95_ms],
      ['总大小',mb(m.bytes),'≤ '+policy.max_model_bytes/1000000+' MB',m.bytes<=policy.max_model_bytes]
    ]) {
      const card=el('div',label,'gateItem'+(pass?'':' fail'));
      card.append(el('b',value),el('span',goal));
      cards.append(card);
    }
  }
  $('gateText').classList.toggle('fail',!v.eligible);
  $('gateText').textContent=(v.eligible?'':v.reasons.join('，')+'。')+
    (m&&!v.lite&&!v.custom?'原版按当轮归档的 6 张验证结果准入，下方耗时取自同机复测。':m?'准入使用固定的 6 张开发验证票。':'')+
    (!v.eligible?'仍可单独试用。':'');
  const share=Number($('share').value);
  $('routeHint').textContent= !v.eligible?'该版本暂不能接收线上流量。':
    now.share<100?'当前正在灰度运行。可以全量切换到所选版本，或回滚恢复之前的分配。':
    now.primary.tag===v.id?'当前版本已处理全部流量。':
    share===100?'部署后，新请求全部使用 '+v.title+'。':
    '按票面固定分流，约 '+share+'% 使用 '+v.title+'，其余使用 '+now.primary.title+'。';
  renderCompare(v);
  enable();
}
function drawState(data,selection) {
  state=data;
  $('qa').hidden=!data.sandbox;
  const active=data.current;
  drawQueue(data.pending);
  $('currentLine').textContent='当前部署 '+activeLabel(active);
  demoLabel();
  $('activeTitle').textContent='当前部署 '+activeLabel(active);
  const target=data.history.find(e=>e.id===active.rollback);
  $('backSummary').textContent=active.rollback==null?'已在初始部署，没有更早的版本。':
      '回滚将恢复 '+(target?activeLabel(target):'部署 #'+active.rollback);
  const select=$('candidate');
  select.replaceChildren();
  for (const [lite,label] of [[false,'原版'],[true,'轻量版']]) {
    const group=el('optgroup');
    group.label=label;
    for (const v of data.versions.filter(v=>!!v.lite===lite)) {
      group.append(new Option(v.title+' · '+(v.eligible?'可部署':v.metrics?'未通过':'待验收'),v.id));
    }
    if (group.children.length) select.append(group);
  }
  const preferred=data.versions.find(v=>v.eligible&&v.id!==active.primary.tag);
  select.value=getVersion(selection)?.id || (active.share===100&&preferred?.id) || active.primary.tag;
  $('share').value='100';
  $('events').replaceChildren();
  for (const item of data.history) {
    const row=el('div',null,'onBar');
    const action=item.action==='rollback'?'恢复 #'+item.restored:item.action==='initial'?'初始':'部署';
    row.append(el('b',activeLabel(item)),el('span',action+(item.when?' · '+new Date(item.when).toLocaleString('zh-CN',{hour12:false}):'')));
    $('events').append(row);
  }
  showCandidate();
}
// 先取得服务端保存的去元数据图，再替换当前页面。上传或识别失败时仍能核验上一张。
async function showPhoto(result) {
  const {row,request:req}=result;
  const img=new Image();
  img.src='/api/user-test/'+encodeURIComponent(req.tag)+'/photo/'+row.key;
  try { await img.decode(); } catch { throw new Error('票面读取未完成，请重新选择这张票。'); }
  if (img.naturalWidth!==row.width||img.naturalHeight!==row.height) throw new Error('票面尺寸与预测不一致。');
  last=result;
  currentImage=img;
  const pred=row.prediction, hit=pred.lines[0];
  $('photoTitle').textContent=row.name;
  $('photoTitle').title=row.name;
  $('startHint').hidden=true;
  $('enlarge').hidden=$('receiptImage').hidden=$('usedModel').hidden=false;
  $('paperArea').setAttribute('aria-label','放大查看 '+row.name);
  $('pixels').textContent=row.width+' × '+row.height;
  $('imageNote').textContent=hit?'模型检测框':'未检出金额框';
  $('imageNote').classList.toggle('frame',!!hit);
  drawPaper($('receiptImage'),1700);
  $('resultCrop').hidden=!hit;
  if (hit) {
    const [x,y,r,b]=hit.box, c=$('resultCrop');
    const scale=Math.min(1,420/(r-x),180/(b-y));
    c.width=Math.max(1,Math.round((r-x)*scale));
    c.height=Math.max(1,Math.round((b-y)*scale));
    c.getContext('2d').drawImage(img,x,y,r-x,b-y,0,0,c.width,c.height);
  }
  $('duration').textContent=(req.duplicate?'原识别 ':'')+pred.ms+' ms';
  $('resultAmount').textContent=pred.amount||(hit?'未读清':'未定位');
  $('resultDetail').textContent=hit?'检测置信度 '+fmt(hit.score*100,1)+'% · 请核对绿色框和读数':'请核对票面，漏检可直接上报。';
  $('usedModel').textContent='识别部署 #'+req.deployment+' · '+result.title+
    (req.share<100?(req.branch==='primary'?' · 灰度':' · 原版流量'):'')+(req.duplicate?' · 已有记录':'');
  $('usedModel').title=pred.version+' / '+req.id;
  $('answer').value=row.correction;
  renderReview();
  drawQueue(result.pending);
}
function drawPaper(canvas,maxSide) {
  const {width:w,height:h,prediction:p}=last.row;
  const scale=Math.min(1,maxSide/Math.max(w,h));
  canvas.width=Math.max(1,Math.round(w*scale));
  canvas.height=Math.max(1,Math.round(h*scale));
  const ctx=canvas.getContext('2d');
  ctx.scale(canvas.width/w,canvas.height/h);
  ctx.drawImage(currentImage,0,0);
  if (p.lines.length) {
    const [x,y,r,b]=p.lines[0].box;
    ctx.strokeStyle='#007556';
    ctx.fillStyle='rgba(0,169,119,.16)';
    ctx.lineWidth=Math.max(2,Math.min((b-y)/4,Math.max(w,h)/(canvas.id==='largeImage'?480:242)));
    ctx.fillRect(x,y,r-x,b-y);
    ctx.strokeRect(x,y,r-x,b-y);
  }
}
function setZoom(value) {
  zoom=Math.min(5,Math.max(1,value));
  $('largeImage').style.width=Math.round(($('magnifier').clientWidth-26)*zoom)+'px';
  $('zoomLess').disabled=zoom<=1;
  $('zoomMore').disabled=zoom>=5;
}
function enlarge() {
  if (!last) return;
  drawPaper($('largeImage'),4200);
  $('zoomDialog').showModal();
  setZoom(1);
  const view=$('magnifier'), box=last.row.prediction.lines[0]?.box;
  view.scrollTop=box? ((box[1]+box[3])/(2*last.row.height)*$('largeImage').offsetHeight - view.clientHeight/2):0;
}
function choose(kind) {
  choice=kind;
  for (const b of all('[data-result]')) b.setAttribute('aria-pressed',String(b.dataset.result===kind));
  const error=kind&&kind!=='correct';
  $('amountEdit').hidden=!error;
  $('reportBtn').textContent=error?'报错并送标':kind?'确认正确':'提交反馈';
  $('reviewHint').textContent=error?'将保存原预测、错误类型和更正金额，并在 Label Studio 创建任务。':
    kind?'只记录本次核验，不创建标注任务。':'请选择核验结果。框中的是其他行时，请选“框错行”。';
  enable();
}
function renderReview() {
  const {row,request:req,project}=last;
  const editable=row.state==='unchecked'||row.state==='checked'&&row.kind!=='correct';
  $('howto').hidden=true;
  $('onReview').hidden=!editable;
  $('onDone').hidden=editable;
  $('returnLink').href=testUrl(req.tag)+(row.kind==='correct'?'':'#return');
  if (editable) {
    choose(row.kind || (!row.prediction.lines.length?'miss':''));
    return;
  }
  const texts={
    checked:['已确认正确','核验结果已保存。可在用户测试中重新检查。'],
    sending:['反馈已保存，待重试','标注平台还未确认任务。可在这里重试，无需再次上传。'],
    pending:['已加入标注队列','请打开任务核对金额框和文字。标注提交后，点击同步标注。'],
    ready:['标注已复核','正式金额 '+row.label.amount+'，可在回流页勾选加入下一轮。'],
    invalid:['标注需要修改',row.reason||'请打开标注任务修改并重新提交。']
  };
  const [title,detail]=texts[row.state];
  $('doneTitle').textContent=title;
  $('doneText').textContent=(row.kind==='correct'?'':errors[row.kind]+(row.correction?' · 更正为 '+row.correction:'')+'。')+detail;
  $('retryBtn').hidden=row.state!=='sending';
  $('task').hidden=$('readTask').hidden=!row.task;
  if (row.task) {
    $('task').textContent='打开标注任务 #'+row.task+' ↗';
    $('task').href=state.studio+'/projects/'+project+'/data?tab=1&task='+row.task;
  }
}
function demoLabel() {
  const hasDemo=demoIndex>=0 && last?.request.source==='wildreceipt_demo';
  $('demoBtn').textContent=!hasDemo?'演示小票':last.request.deployment===state.current.id?'换张演示票':'再测这张票';
}
function recognize(input) {
  return run('正在识别小票，首次加载模型需要几秒…',async()=>{
    if (input&&input.size>12*1024*1024) throw new Error('请上传不超过 12 MB 的 JPG 或 PNG。');
    const same=demoIndex>=0&&last?.request.deployment!==state.current.id;
    const next=same?demoIndex:(demoIndex+1)%demoCodes.length;
    const result=input?await api('recognize',input):await api('demo/'+demoCodes[next],{});
    await showPhoto(result);
    demoIndex=input?-1:next;
    demoLabel();
    if (state.current.id!==result.request.deployment) drawState(await api('state'));
    if (result.request.duplicate) return {text:'这个版本已识别过这张票，已打开原记录。重复上报不会新增任务。'};
  });
}
function submit(retry=false) {
  const row=last.row,kind=retry?row.kind:choice;
  const correction=kind==='correct'?'':retry?row.correction:$('answer').value.trim();
  return run(kind==='correct'?'正在保存核验…':'正在保存反馈并请求标注任务…',async()=>{
    const data=await api('feedback',{request:last.request.id,kind,correction,revision:row.revision});
    Object.assign(last,data);
    renderReview();
    drawQueue(data.pending);
    if(data.warning) return {text:data.warning,bad:true};
  });
}
$('readTask').onclick=()=>run('正在同步本次标注…',async()=>{
  const data=await api('sync',{request:last.request.id});
  Object.assign(last,data);
  renderReview();
  drawQueue(data.pending);
  if (data.row.state==='pending') return {text:'标注平台还没有正式提交的结果，待处理数量不变。'};
});
$('reportBtn').onclick=()=>submit();
$('retryBtn').onclick=()=>submit(true);
for (const btn of all('[data-result]')) btn.onclick=()=>choose(btn.dataset.result);
$('enlarge').onclick=enlarge;
$('zoomMore').onclick=()=>setZoom(zoom+.5);
$('zoomLess').onclick=()=>setZoom(zoom-.5);
$('zoomDialog').onclose=()=>{ $('largeImage').width=0; };
$('file').onchange=()=>{
  const file=$('file').files[0];
  $('file').value='';
  if (file) recognize(file);
};
$('demoBtn').onclick=()=>recognize(null);
$('uploadBtn').onclick=()=>$('file').click();
$('paperArea').onclick=()=>last?enlarge():$('file').click();
const paper=$('paperArea');
for (const type of ['dragenter','dragover','dragleave','drop']) paper.addEventListener(type,e=>{
  e.preventDefault();
  paper.classList.toggle('drag',!busy&&(type==='dragenter'||type==='dragover'));
  if (type==='drop'&&!busy&&state&&e.dataTransfer.files.length) recognize(e.dataTransfer.files[0]);
});
for (const b of all('[data-close]')) b.onclick=()=>b.closest('dialog').close();
// 切换与回滚必须带上画面中的部署编号。发生并发变更时由服务拒绝，留给用户刷新后重新确认。
function manage(action) {
  const rollback=action==='rollback';
  const body={expected:state.current.id};
  if (!rollback) Object.assign(body,{tag:currentPick().id,share:Number($('share').value)});
  return run(rollback?'正在核对历史部署…':'正在校验候选权重与准入记录…',async()=>{
    const result=await api(action,body);
    drawState(await api('state'),result.primary.tag);
    return {text:(rollback?'已回滚，':'已切换，')+'新部署 '+activeLabel(result)+(last?'。当前票仍按识别时的版本上报。':'。')};
  },true);
}
$('manager').oncancel=e=>{ if (busy) e.preventDefault(); };
$('manageBtn').onclick=()=>run('正在刷新版本…',async()=>{
  drawState(await api('state'));
  note('',false,'manageMessage');
  $('manager').showModal();
  $('managerBody').scrollTop=0;
});
$('refreshVersions').onclick=()=>run('正在刷新记录…',async()=>{
  drawState(await api('state'),$('candidate').value);
  return {text:'已读取最新部署。'};
},true);
$('candidate').onchange=$('share').onchange=()=>{
  note('',false,'manageMessage');
  showCandidate();
};
$('publish').onclick=()=>manage('deploy');
$('rollback').onclick=()=>manage('rollback');
$('validate').onclick=()=>run('正在导出 FP16 并用同一批验证票交替计时，请稍候…',async()=>{
  const v=currentPick();
  await api('validate/'+encodeURIComponent(v.id),{});
  drawState(await api('state'),v.id);
  return {text:'实测完成，已列出原版和轻量版。当前部署保持不变。'};
},true);
$('pendingBtn').onclick=()=>run('正在查询待处理任务…',async()=>{
  drawQueue(await api('pending'));
  $('pendingDialog').showModal();
});
document.addEventListener('visibilitychange',async()=>{
  if (!document.hidden&&state&&!busy) {
    try {
      const counts=await api('pending');
      if (!busy) drawQueue(counts);
    } catch { /* 页面仍显示上次确认的数目，点击待处理可重试。 */ }
  }
});
run('',async()=>{
  const query=new URLSearchParams(location.search);
  const selected=query.get('manage');
  drawState(await api('state'),selected);
  if (query.has('manage')) {
    $('manager').showModal();
    if (selected&&!getVersion(selected)) note('这个候选版本不可用，请重新选择。',true,'manageMessage');
  }
});
