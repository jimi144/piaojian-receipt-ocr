'use strict';
import {trainingWorkspace} from '/local.js';
import {prelabelPanel} from '/user-prelabel.js';
let trainer, chosenSet='', trainingLock=false, jobs=[], loadingTrainer=null;
const rememberKey='receipt.iteration.model';
const resume=()=>{try{return localStorage.getItem(rememberKey)}catch{return ''}};
// 所有可回流的票都用服务端原预测的指纹定位，客户端只提交人工判断和勾选。
const $ = id => document.getElementById(id);
const many = selector => [...document.querySelectorAll(selector)];
const node = (tag, text, cls) => {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  if (cls) e.className = cls;
  return e;
};
const anchor = (text, href, cls) => {
  const e = node('a',text,cls);
  e.href = href;
  return e;
};
const types = {correct:'正确',miss:'漏检',wrong_box:'框错行',wrong_text:'数字读错'};
const states = {unchecked:'待核验',checked:'可送标',sending:'待重试',pending:'待标注',invalid:'需修改',ready:'已复核'};
const modes = {both:'检测和识别',detector:'YOLO 检测',ocr:'OCR 识别'};
let catalog, tag, info, focusKey, photo, busy=false, step='check', stopAfter=false;
let kind='', renderId=0, zoomWidth=0;
let selected=new Set();
const drafts=new Map();
const apiRoot='/api/user-test';
const path=(suffix='')=>apiRoot+'/'+tag+suffix;
const testUrl=(key,view='check')=>'/user-test?model='+encodeURIComponent(key)+(view==='check'?'':'#'+view);
const trainUrl=id=>'/local?model='+encodeURIComponent(tag.replace(/^fp16-/,''))+(id?'&dataset='+encodeURIComponent(id):'');
const current=()=>info?.rows.find(r=>r.key===focusKey);
const canSend=r=>['checked','sending'].includes(r.state);
const ready=r=>r.state==='ready';
const editable=r=>['unchecked','checked'].includes(r.state);
const isError=r=>!!r.kind&&r.kind!=='correct';
const stage=()=>['prelabel','return','sets','trial','continue'].includes(location.hash.slice(1))?location.hash.slice(1):'check';
const fmt=d=>new Date(d).toLocaleString('zh-CN',{hour12:false});
function say(text='',bad=false){
  $('notice').hidden=!text;
  $('notice').textContent=text;
  $('notice').classList.toggle('error',bad);
  $('notice').setAttribute('role',bad?'alert':'status');
}
async function api(url, payload, filename){
  const opts={cache:'no-store'};
  if(payload!==undefined){
    opts.method='POST';
    opts.headers={'X-Receipt-Copy':'1'};
    if(payload instanceof Blob){
      opts.headers['Content-Type']=/\.png$/i.test(filename)?'image/png':'image/jpeg';
      opts.headers['X-Ticket-Name']=encodeURIComponent(filename);
      opts.body=payload;
    }else{
      opts.headers['Content-Type']='application/json';
      opts.body=JSON.stringify(payload);
    }
  }
  let res;
  try{res=await fetch(url,opts)}catch{throw new Error('本机工作台未连接，请确认 8778 服务正在运行。')}
  const data=await res.json().catch(()=>null);
  if(!res.ok||!data)throw new Error(typeof data?.detail==='string'?data.detail:'请求未完成，请刷新后重试。');
  return data;
}
function lock(message=''){
  busy=!!message;
  $('working').hidden=!busy;
  $('action').textContent=message;
  $('drop').disabled=busy||!info;
  $('iteration').inert=busy;
  $('prelabelView').inert=busy;
  lockSteps();
  for(const btn of many('#desk button,#returnView button,#returnView input,#ticketFilter,#correction'))btn.disabled=busy;
  if(!busy&&info){
    setVerdict();
    if(step==='return')renderTable();else syncButtons();
  }
}
function switchTo(value,write=true,preferred){
  if(value==='continue'&&info)value=nextStep();
  step=value;
  for(const b of many('[data-step]')){
    const active=b.dataset.step===step;
    b.setAttribute('aria-pressed',String(active));
    $(b.dataset.step+'View').hidden=!active;
  }
  if(write&&tag)history.replaceState(null,'',testUrl(tag,step));
  if(!info)return;
  if(step==='check')renderDesk();
  if(step==='prelabel')prelabels.render(info,tag,catalog,preferred);
  if(step==='return')renderTable();
  if(step==='sets'||step==='trial')renderSets();
  nextAction();
}
for(const b of many('[data-step]'))b.onclick=()=>{say();switchTo(b.dataset.step)};
window.addEventListener('hashchange',()=>{if(info&&!busy&&!trainingLock)switchTo(stage())});

function header(){
  const s=info.stats;
  document.body.classList.toggle('hasRows',s.total>0);
  $('nCheck').textContent=s.checked+'/'+s.total;
  const assisted=info.rows.filter(r=>r.prelabel_model!==tag).length;
  const compared=info.rows.filter(r=>Object.keys(r.candidates).length).length;
  $('nPre').textContent=assisted?'已采用 '+assisted:compared?'已对比 '+compared:'默认';
  $('nPre').title='采用其他模型预标注 '+assisted+' 张';
  $('nReturn').textContent='已复核 '+s.ready;
  $('nReturn').title='用户报错 '+s.errors+' 张';
  $('nSets').textContent=info.outputs.length+' 份';
  try{localStorage.setItem(rememberKey,tag)}catch{}
  jobs=info.outputs.flatMap(set=>set.jobs.map(j=>({...j,dataset:set.id})));
  nextAction();
  $('csv').hidden=!s.total;
  $('csv').href=path('/records.csv');
  $('selfTrain').href=trainUrl();
  $('studio').hidden=!info.project;
  if(info.project)$('studio').href=catalog.studio+'/projects/'+info.project+'/data';
  const model=catalog.choices.find(m=>m.id===tag);
  let note='训练 '+model.train+' 张';
  const m=model.metrics;
  if(m){
    const [label,score]=m.joint!=null?['框与金额都对',m.joint]:
      m.localized!=null?['框正确',m.localized]:['裁剪图读对',m.crop_exact];
    note+=' · 验证集'+label+' '+score+'/'+model.val;
    $('modelNote').classList.toggle('low',score===0);
  }else{
    note+=' · 原实验模型';
    $('modelNote').classList.remove('low');
  }
  $('modelNote').textContent=note;
  $('modelNote').title=model.title+(model.custom?' · '+modes[model.mode]:'');
  $('returnStats').textContent='已核验 '+s.checked+' 张，正确 '+s.correct+' 张，漏检 '+s.miss+' 张，框错行 '+s.wrong_box+
    ' 张，数字读错 '+s.wrong_text+' 张。待处理 '+s.pending+' 张，已复核 '+s.ready+' 张。';
  const pending=info.rows.find(r=>r.task&&['invalid','pending'].includes(r.state));
  $('pendingTask').hidden=!pending;
  if(pending){
    $('pendingTask').href=taskLink(pending).href;
    $('pendingTask').textContent='复核 '+pending.name+' · #'+pending.task+' ↗';
  }
}
function update(data,activeKey){
  info=data;
  focusKey=activeKey||focusKey;
  if(!current())focusKey=info.rows.find(r=>!r.kind)?.key||info.rows[0]?.key;
  const valid=new Set(info.rows.filter(r=>canSend(r)||ready(r)).map(r=>r.key));
  selected=new Set([...selected].filter(k=>valid.has(k)));
  header();switchTo(step);
}
async function load(requested,view=step){
  if(busy||trainingLock)return;
  say();lock('正在读取模型和核验记录…');
  try{
    const next=await api(apiRoot);
    const list=next.choices;
    if(!list?.length)throw new Error('还没有可用的模型。');
    const found=list.find(m=>m.id===requested);
    if(requested&&!found)throw new Error('指定的模型尚未完成或不可用，请从本地训练记录重新进入。');
    let last=resume();
    if(!requested&&!list.some(m=>m.id===last)){
      try{last=Object.keys((await api('/api/online/pending')).by_model)[0]}catch{}
    }
    const key=found?.id||list.find(m=>m.id===last)?.id||list.find(m=>m.custom)?.id||'v0';
    const data=await api(apiRoot+'/'+key);
    if(tag!==key){
      chosenSet='';focusKey=null;selected.clear();drafts.clear();$('ticketFilter').value='all';
      $('failures').hidden=true;
    }
    catalog=next;tag=key;step=view;
    $('qa').hidden=!catalog.sandbox;
    $('model').replaceChildren();
    for(const [custom,lite] of [[true,false],[true,true],[false,false],[false,true]]){
      const entries=list.filter(m=>m.custom===custom&&!!m.lite===lite);
      if(!entries.length)continue;
      const group=node('optgroup');group.label=(custom?'本地训练完成':'原三轮模型')+(lite?' · 轻量版':'');
      for(const m of entries)group.append(new Option(m.title,m.id));
      $('model').append(group);
    }
    $('model').value=key;
    update(data);
  }catch(e){
    if(tag)$('model').value=tag;
    say(e.message,true);
  }finally{lock()}
}
$('model').onchange=()=>load($('model').value,'check');
$('refreshTickets').onclick=()=>load(tag);
function choose(btn,input){
  $(btn).onclick=()=>$(input).click();
  $(input).onchange=()=>{
    const files=Array.from($(input).files);
    $(input).value='';
    if(files.length)processFiles(files);
  };
}
choose('openFolder','directory');
choose('openFiles','files');
$('drop').onclick=()=>$('files').click();
for(const name of ['drop','picture']){
  const target=$(name);
  target.ondragover=e=>{e.preventDefault();if(!busy)target.classList.add('drag')};
  target.ondragleave=()=>target.classList.remove('drag');
  target.ondrop=e=>{
    e.preventDefault();target.classList.remove('drag');
    if(!busy&&e.dataTransfer.files.length)processFiles([...e.dataTransfer.files]);
  };
}
$('stop').onclick=()=>{stopAfter=true;$('stop').disabled=true;$('stop').textContent='正在停止…'};
function beginBatch(count){
  stopAfter=false;
  $('stop').hidden=count<2;
  $('stop').disabled=false;$('stop').textContent='本张后停止';
}
async function processFiles(files){
  if(!info||busy)return;
  const queue=files.filter(f=>/\.(jpe?g|png)$/i.test(f.name)&&!f.name.startsWith('.'));
  say();$('failures').hidden=true;
  if(!queue.length)return say('没有找到 JPG 或 PNG 小票。',true);
  if(queue.length>500)return say('每次最多选择 500 张小票，请分批上传。',true);
  lock('准备识别…');
  beginBatch(queue.length);
  const errors=[];
  let added=0,repeated=0,first=null,finished=0;
  try{
    for(const file of queue){
      if(stopAfter)break;
      $('action').textContent='识别 '+(finished+1)+' / '+queue.length+' · '+file.name+(finished?'':' · 首次加载模型需要几秒');
      try{
        if(!file.size||file.size>12*1024**2)throw new Error('请选择 12 MB 以内的非空图片。');
        const result=await api(path('/scan'),file,file.name);
        first=first||result.row.key;
        if(result.duplicate)repeated++;else added++;
      }catch(e){errors.push(file.name+' · '+e.message)}
      finished++;
    }
    if(first&&step!=='prelabel')step='check';
    update(await api(path()),first);
    const message=(finished<queue.length?'已停止。':'')+'新增 '+added+' 张'+(repeated?'，重复 '+repeated+' 张，已保留原结果':'')+
      (errors.length?'，未识别 '+errors.length+' 张':'')+'。';
    say(message+(first?(step==='prelabel'?'可生成预标注，送标前请先核验原预测。':'请核对实付金额和所在行。'):''),!first);
  }catch(e){say(e.message,true)}
  finally{
    $('stop').hidden=true;
    $('failures').hidden=!errors.length;
    $('failureTitle').textContent=errors.length===1?errors[0]:'查看 '+errors.length+' 个未处理文件';
    $('failedFiles').replaceChildren(...(errors.length===1?[]:errors.map(x=>node('li',x))));
    $('failures').open=false;
    lock();
  }
}
// 票面叠层只负责显示。服务端以未经绘制的原图和原图坐标训练。
function paint(canvas,image,r,size){
  const scale=Math.min(1,size/Math.max(image.width,image.height));
  canvas.width=Math.max(1,Math.round(image.width*scale));
  canvas.height=Math.max(1,Math.round(image.height*scale));
  const ctx=canvas.getContext('2d');
  ctx.drawImage(image,0,0,canvas.width,canvas.height);
  const line=r.prediction.lines[0],unit=Math.max(2,Math.max(canvas.width,canvas.height)/290);
  for(const [box,isTruth] of [[line?.box,false],[r.label.box,true]]){
    if(!box)continue;
    const [x,y,right,bottom]=box.map(v=>v*scale);
    ctx.fillStyle=isTruth?'#d287260e':'#21be8b26';
    ctx.fillRect(x,y,right-x,bottom-y);
    ctx.strokeStyle=isTruth?'#b94f00':'#007455';
    ctx.lineWidth=unit;
    ctx.setLineDash(isTruth?[2*unit,unit]:[]);
    ctx.strokeRect(x,y,right-x,bottom-y);
  }
}
function drawCrop(image,box,canvas=$('crop')){
  canvas.hidden=true;
  if(!box)return;
  const [x,y,right,bottom]=box;
  const a=Math.max(x-3,0),b=Math.max(y-3,0);
  const w=Math.min(right+3,image.width)-a,h=Math.min(bottom+3,image.height)-b;
  const scale=Math.min(4,500/w,132/h);
  canvas.width=Math.max(1,Math.round(w*scale));canvas.height=Math.max(1,Math.round(h*scale));
  canvas.getContext('2d').drawImage(image,a,b,w,h,0,0,canvas.width,canvas.height);
  canvas.hidden=false;
}
function openZoom(){
  showZoom(photo,current());
}
function showZoom(image,row){
  if(!image||!row)return;
  $('zoomName').textContent=row.name;
  paint($('large'),image,row,4200);
  $('zoom').showModal();
  zoomWidth=Math.max(300,$('zoomScroll').clientWidth-45);
  $('large').style.width=zoomWidth+'px';
  $('zoomScroll').scrollTo(0,0);
}
$('plus').onclick=()=>{$('large').style.width=(zoomWidth=Math.min(6000,zoomWidth*1.35))+'px'};
$('minus').onclick=()=>{$('large').style.width=(zoomWidth=Math.max(210,zoomWidth/1.35))+'px'};
$('zoomIn').onclick=$('picture').onclick=openZoom;
$('closeZoom').onclick=()=>$('zoom').close();

function taskLink(r){
  const a=anchor('任务 #'+r.task,catalog.studio+'/projects/'+info.project+'/data?tab=1&task='+r.task);
  a.target='_blank';a.rel='noreferrer';
  return a;
}
function renderDesk(){
  const r=current();
  $('desk').hidden=!r;$('utEmpty').hidden=!!r;
  photo=null;
  const rev=++renderId;
  if(!r)return;
  const list=$('tickets'),frag=document.createDocumentFragment();
  const scrollY=list.scrollTop,scrollX=list.scrollLeft;
  $('position').textContent=(info.rows.indexOf(r)+1)+' / '+info.rows.length;
  for(const row of info.rows){
    const btn=node('button',null,'utTicket'),t=node('span');
    const img=node('img');
    img.loading='lazy';img.alt='';img.src=path('/photo/'+row.key);
    btn.title=row.name;
    btn.setAttribute('aria-pressed',String(row.key===r.key));
    btn.onclick=()=>{if(busy)return;focusKey=row.key;say();renderDesk()};
    const name=drafts.has(row.key)?'未保存':row.kind?types[row.kind]:'待核验';
    t.append(node('b',row.name),node('small',name+(editable(row)?'':' · '+states[row.state]),
      row.kind?(isError(row)?'bad':'good'):''));
    btn.append(img,t);frag.append(btn);
  }
  list.replaceChildren(frag);list.scrollTop=scrollY;list.scrollLeft=scrollX;
  const active=list.querySelector('[aria-pressed="true"]');
  if(active){
    const a=active.getBoundingClientRect(),box=list.getBoundingClientRect();
    if(a.top<box.top||a.bottom>box.bottom)list.scrollTop+=a.top-box.top-8;
    if(a.left<box.left||a.right>box.right)list.scrollLeft+=a.left-box.left-8;
  }
  $('ticketName').textContent=r.name;
  $('ticketName').title=r.name+' · '+r.code;
  $('truthLegend').hidden=!r.label.box;
  $('pixelSize').textContent=r.width+' × '+r.height;
  const p=r.prediction, line=p.lines[0];
  $('timing').textContent=p.ms+' ms';
  $('timing').title='单张耗时，首次识别包含模型加载。';
  $('amount').textContent=p.amount||(line?'读数无效':'未检出');
  $('detection').textContent=!line?'未找到实付金额框':('检测置信度 '+Math.round(line.score*100)+'%'+
    (!p.amount&&line.text?' · 原始读数 '+line.text:''));
  $('photo').hidden=true;
  $('crop').hidden=true;
  $('pictureStatus').hidden=false;
  $('pictureStatus').textContent='载入票面…';
  const im=new Image();
  im.onload=()=>{
    if(renderId!==rev)return;
    photo=im;paint($('photo'),im,r,2400);drawCrop(im,line?.box);
    $('photo').hidden=false;$('pictureStatus').hidden=true;
    setVerdict();
  };
  im.onerror=()=>{
    if(renderId===rev)$('pictureStatus').textContent='无法读取留存图，请刷新后重试。';
  };
  im.src=path('/photo/'+r.key);
  const draft=drafts.get(r.key);
  kind=draft?.kind||r.kind||(!line?'miss':'');
  $('correction').value=draft?.correction??r.correction;
  $('judge').hidden=!editable(r);
  $('saved').hidden=editable(r);
  $('saved').replaceChildren();
  if(!editable(r)){
    $('saved').append(node('b','用户核验 · '+types[r.kind]),node('p',states[r.state]+(r.reason?' · '+r.reason:'')));
    if(r.correction)$('saved').append(node('p','用户更正金额 '+r.correction));
    if(r.verdict)$('saved').append(node('p','复核金额 '+r.label.amount+' · 模型'+types[r.verdict.kind]));
    if(r.task)$('saved').append(taskLink(r));
    if(r.state==='sending'){
      const retry=node('button','重试送标','light');
      retry.onclick=()=>saveVerdict(true,true);
      $('saved').append(retry);
    }
  }
  $('reviewLink').hidden=!info.stats.total;
  $('reviewLink').title=editable(r)?'可先对比预标注，送标前请保存核验。':'已送标，可对比不同模型的结果。';
  setVerdict();
}
const pendingNext=()=> {
  const i=info.rows.findIndex(r=>r.key===focusKey);
  return [...info.rows.slice(i+1),...info.rows.slice(0,i)].find(r=>!r.kind);
};
function setVerdict(){
  const r=current();
  if(!r||step!=='check')return;
  const hasBox=!!r.prediction.lines.length;
  for(const b of many('[data-kind]')){
    const k=b.dataset.kind;
    b.disabled=busy||!editable(r)||(k==='miss'?hasBox:!hasBox)||(k==='correct'&&!r.prediction.amount);
    b.setAttribute('aria-pressed',String(k===kind));
  }
  $('correctionField').hidden=!kind||kind==='correct';
  $('save').disabled=busy||!kind||!photo||!editable(r);
  $('reportNow').hidden=!kind||kind==='correct';
  $('reportNow').disabled=$('save').disabled||$('reportNow').hidden;
  $('save').textContent=pendingNext()?'保存并核验下一张':'保存并选择预标注';
  $('reportNow').title='直接使用当前送标来源。要更换模型，请先保存并进入「模型预标注」。';
  $('kindHint').textContent=({
    correct:'金额和所在行都正确，才选“确认正确”。',
    miss:'没有检测框。可先换模型预标注，或在 Label Studio 补画金额框。',
    wrong_box:'框到了小计、折扣、收款或找零等其他位置。',
    wrong_text:'框的位置对，但数字读错或没有有效读数。'
  })[kind]||'核对最终应付金额和绿色框的位置。';
}
function remember(){
  const r=current();
  if(r)drafts.set(r.key,{kind,correction:$('correction').value});
}
for(const b of many('[data-kind]'))b.onclick=()=>{kind=b.dataset.kind;remember();setVerdict()};
$('correction').oninput=remember;
$('reviewLink').onclick=()=>{say();switchTo('prelabel',true,focusKey)};
$('save').onclick=()=>saveVerdict(false);
$('reportNow').onclick=()=>saveVerdict(true);
async function saveVerdict(send,retry=false){
  const r=current();
  if(!r||busy||(retry?r.state!=='sending':$(send?'reportNow':'save').disabled))return;
  const verdict=retry?r.kind:kind;
  const correction=retry?r.correction:verdict==='correct'?'':$('correction').value.trim();
  if(correction&&!/^[0-9]{1,9}\.[0-9]{2}$/.test(correction)){
    $('correction').focus();return say('金额请保留两位小数，例如 3.90。',true);
  }
  const next=pendingNext();
  lock(send?'正在保存报错并请求标注任务…':'正在保存核验记录…');say();
  try{
    const result=await api(path(send?'/report-error':'/feedback'),{key:r.key,kind:verdict,correction,revision:r.revision});
    drafts.delete(r.key);
    const data=await api(path());
    if(send){
      update(data,r.key);
      if(result.warning)say(result.warning,true);
      else say('已生成标注任务 #'+result.row.task+'。本版本待处理 '+data.stats.pending+' 张。');
      return;
    }
    if(!next)step='prelabel';
    update(data,next?.key);
    say(r.name+' 已保存。'+(next?'已切换到下一张待核验小票。':'可换模型预标注，或直接进入「挑选回流」。'));
  }catch(e){say(e.message,true)}
  finally{lock()}
};
// 只有可送标和已复核两类可以选择；每个动作只处理勾选中符合该动作的票。
const listed=()=>info.rows.filter(r=>{
  switch($('ticketFilter').value){
    case 'available':return canSend(r);
    case 'ready':return ready(r);
    case 'pending':return ['pending','invalid','sending'].includes(r.state);
    case 'errors':return isError(r);
    default:return true;
  }
});
const picks=fn=>info.rows.filter(r=>selected.has(r.key)&&fn(r));
function syncButtons(){
  if(!info)return;
  const send=picks(canSend).length,create=picks(ready).length;
  const visible=listed().filter(r=>ready(r)||canSend(r));
  const count=visible.filter(r=>selected.has(r.key)).length;
  $('selected').textContent='已勾选 '+selected.size+' 张 · 可送标 '+send+' · 可入集 '+create;
  $('send').disabled=busy||!send;
  $('create').disabled=busy||!create;
  $('send').classList.toggle('primary',!create||!!send);
  $('create').classList.toggle('primary',!!create&&!send);
  $('send').textContent='送到 Label Studio'+(send?' ('+send+')':'');
  $('create').textContent='生成训练集'+(create?' ('+create+')':'');
  $('sync').disabled=busy||!info.project||!info.rows.some(r=>r.task);
  $('pickErrors').disabled=busy||!visible.some(r=>canSend(r)&&isError(r));
  $('pickReady').disabled=busy||!visible.some(ready);
  $('clear').disabled=busy||!selected.size;
  $('pickAll').disabled=busy||!visible.length;
  $('pickAll').checked=!!count&&count===visible.length;
  $('pickAll').indeterminate=!!count&&count!==visible.length;
  $('how').textContent=send&&create?'已选不同阶段的票。每个按钮只处理对应阶段的勾选项。':
    create?'只使用正式标注，生成后还可以调整训练票和参数。':
    send?'只发送勾选的票。正确票也可送标，留作补充样本。':
    info.stats.pending?'打开右侧标注任务，修正金额框和文字并提交，再点“同步标注”。':
    info.stats.ready?'勾选已复核票，生成下一轮训练集。':
    info.stats.checked?'可勾选任意已核验的票，或一键选中报错票。':'先上传小票并核验识别结果。';
}
function renderTable(){
  const frag=document.createDocumentFragment(),rows=listed();
  for(const r of rows){
    const tr=node('tr');
    const td=(text,cls)=>{const cell=node('td',text,cls);tr.append(cell);return cell};
    const check=node('input');check.type='checkbox';
    check.setAttribute('aria-label','选择 '+r.name);
    check.checked=selected.has(r.key);
    check.disabled=busy||(!canSend(r)&&!ready(r));
    check.onchange=()=>{if(check.checked)selected.add(r.key);else selected.delete(r.key);syncButtons()};
    td().append(check);
    const name=node('button',r.name,'link');
    name.title='查看票面 · '+r.name;
    name.onclick=()=>{focusKey=r.key;say();switchTo('check')};
    const identity=node('small',r.code+(r.online?' · 识别部署 #'+r.online.deployment:''));
    if(r.online)identity.title='识别请求 '+r.online.id;
    td().append(name,identity);
    td(r.prediction.amount||(r.prediction.lines.length?'读数无效':'未检出'));
    td(types[r.kind]||'待核验',isError(r)?'utState bad':'');
    td(r.correction||'—');
    const alt=r.prelabel_model!==tag;
    const outgoing=alt?r.candidates[r.prelabel_model].prediction:r.prediction;
    const source=catalog.choices.find(m=>m.id===r.prelabel_model)?.title||r.prelabel_model;
    const sent=td(alt?source:'试用模型','plSent');
    sent.title=source;
    sent.append(node('small',(!alt&&r.correction)||outgoing.amount||(outgoing.lines.length?'仅有框':'无预标注')));
    const progress=td();
    progress.append(node('span',states[r.state],'utState '+(ready(r)?'good':r.state==='invalid'?'bad':'')));
    if(r.reason)progress.append(node('small',r.reason));
    const label=td(r.label.amount||'—');
    if(r.verdict)label.append(node('small','模型'+types[r.verdict.kind]));
    if(r.task)td().append(taskLink(r));else td('—');
    frag.append(tr);
  }
  $('returnList').replaceChildren(frag);
  $('noMatches').hidden=!!rows.length;
  syncButtons();
}
$('ticketFilter').onchange=()=>{selected.clear();renderTable()};
$('clear').onclick=()=>{selected.clear();renderTable()};
$('pickErrors').onclick=()=>{
  selected=new Set(listed().filter(r=>canSend(r)&&isError(r)).map(r=>r.key));renderTable();
};
$('pickReady').onclick=()=>{
  selected=new Set(listed().filter(ready).map(r=>r.key));renderTable();
};
$('pickAll').onchange=()=>{
  selected=new Set($('pickAll').checked?listed().filter(r=>ready(r)||canSend(r)).map(r=>r.key):[]);
  renderTable();
};
async function returnAction(action,rows){
  if(busy||!rows.length)return;
  if(action!=='sync'&&rows.length>500)return say('一次最多勾选 500 张票，请分批操作。',true);
  lock({send:'正在按勾选名单送标…',sync:'正在读取已提交的正式标注…',dataset:'正在复查标注和原图，生成独立快照…'}[action]);
  say();
  try{
    let payload;
    if(action==='send')payload={items:rows.map(({key,revision})=>({key,revision}))};
    if(action==='dataset')payload={items:rows.map(({key,label_id})=>({key,label_id})),include_train:$('includeTrain').checked};
    let result;
    if(action==='sync'){
      // 多次上传会累计超过单批上限。同步按小批读取，保留已核验的进度。
      result={total:0,ready:0,invalid:0};
      for(let i=0;i<rows.length;i+=50){
        $('action').textContent='正在同步标注 '+i+' / '+rows.length+'…';
        const part=await api(path('/sync'),{keys:rows.slice(i,i+50).map(r=>r.key)});
        for(const k of Object.keys(result))result[k]+=part[k];
      }
    }else result=await api(path('/'+action),payload);
    const data=await api(path());
    selected.clear();$('ticketFilter').value='all';
    if(action==='dataset'){chosenSet=result.id;step='sets'}
    update(data);
    if(action==='send')say('已送标 '+result.count+' 张。请打开对应任务修正并提交，再回到这里同步标注。');
    if(action==='sync')say('已同步 '+result.total+' 张，'+result.ready+' 张可入集，'+result.invalid+' 张需修改，'+
      (result.total-result.ready-result.invalid)+' 张待提交。',!!result.invalid);
    if(action==='dataset')say('训练集已保存。请在下方核对 '+result.train+' 张训练票和 '+result.val+' 张验证票。');
  }catch(e){
    try{update(await api(path()))}catch{}
    say(e.message,true);
  }finally{lock()}
}
function mixText(){
  const count=picks(ready).length;
  const old=catalog.choices.find(m=>m.id===tag).train;
  $('mixHint').textContent=$('includeTrain').checked?'上一版 '+old+' 张 + 本轮复核 '+count+' 张，共 '+(old+count)+' 张。下一步可逐张调整。':'只用本次选中的 '+count+' 张回流票训练，样本较少时结果可能不稳定。';
}
$('includeTrain').onchange=mixText;
function confirmAction(action){
  const build=action==='dataset',rows=picks(build?ready:canSend);
  if(!rows.length||busy)return;
  $('confirmTitle').textContent=build?'生成下一轮训练集':'确认送到 Label Studio';
  $('confirmNote').textContent=build?'从试用模型继续微调，加入 '+rows.length+' 张已正式复核的小票，验证集保持不变。':
    '共选中 '+rows.length+' 张可送标小票，其中用户报错 '+rows.filter(isError).length+' 张。将上传本机票面预览、预测框和建议金额。';
  $('mix').hidden=!build;
  $('includeTrain').checked=true;mixText();
  const assisted=rows.filter(r=>r.prelabel_model!==tag).length;
  $('confirmDetail').textContent=build?'生成后在本页核对计划，确认后才会启动 GPU 微调。':
    (assisted?assisted+' 张采用其他模型的预标注。':'')+'送标后保留原始反馈，锁定预标注来源。请在标注平台核对金额框和读数，点击 Submit 正式提交。';
  $('ok').textContent=build?'生成训练集':'确认送标';
  $('ok').onclick=()=>{$('confirm').close();returnAction(action,rows)};
  $('confirm').showModal();
}
$('cancel').onclick=()=>$('confirm').close();
$('send').onclick=()=>confirmAction('send');
$('create').onclick=()=>confirmAction('dataset');
$('sync').onclick=()=>returnAction('sync',info.rows.filter(r=>r.task));

function lockSteps(){
  const held=busy||trainingLock||!info;
  for(const item of many('[data-step],#model,#refreshTickets,#continueRound,#openFiles,#openFolder,#roundSets,#backToReturn'))item.disabled=held;
}
function nextStep(){
  if(jobs.some(j=>j.status==='running'))return 'trial';
  const chosen=info.outputs.find(s=>s.id===chosenSet)||info.outputs[0];
  if(chosen)return jobs.some(j=>j.dataset===chosen.id&&j.status==='done')?'trial':'sets';
  if(!info.stats.checked)return 'check';
  return info.stats.pending||info.stats.ready||info.rows.some(r=>r.prelabel_model!==tag)?'return':'prelabel';
}
function nextAction(){
  if(!info)return;
  const run=jobs.some(j=>j.status==='running'),done=jobs.filter(j=>j.status==='done').length;
  $('nTrial').textContent=run?'训练中':done+' 版';
  const dest=nextStep(),btn=$('continueRound');
  btn.textContent={check:'上传新票',prelabel:'选择预标注模型',return:'回流与复核',sets:'核对微调计划',trial:run?'查看训练进度':'试用新模型'}[dest];
  btn.hidden=step===dest||dest==='check'||(step==='prelabel'&&dest==='return');
  btn.onclick=()=>{say();switchTo(dest)};
}
function guide(id,title,detail,label,go){
  const panel=$(id),text=node('div'),button=node('button',label,'primary');
  text.append(node('h2',title),node('p',detail,'muted'));
  button.onclick=go;
  panel.replaceChildren(text,button);
  panel.hidden=false;
}
function guideForReturn(){
  const s=info.stats;
  const pending=info.rows.find(r=>r.task&&['invalid','pending'].includes(r.state));
  const count=info.rows.filter(r=>canSend(r)&&isError(r)).length;
  const title=s.ready?'有 '+s.ready+' 张已复核，可以生成训练集':'还差正式标注，暂时不能启动微调';
  const how=s.ready?'勾选已复核的小票，生成训练集后会自动进入本页的训练配置。':
    pending?'请先在 Label Studio 提交金额框和金额，再回来同步标注。':
    s.checked?'先把核验过的小票送到 Label Studio，至少正式复核 1 张即可微调。':'上传新票，核对金额和位置后再挑选要回流的样本。';
  guide('setGuide',title,how,s.ready?'去选择已复核票':s.checked?'去挑选回流':'去逐张核验',()=>{
    $('ticketFilter').value='all';switchTo(s.checked?'return':'check');
    if(s.ready)$('pickReady').click();
  });
  const p=$('setGuide').querySelector('div');
  if(pending)p.append(taskLink(pending));
  if(count)p.append(node('span',count+' 张报错票可送标','utPending'));
}
// 仅复用本机训练页的静态表单。提交、确认、轮询都由同一份训练逻辑负责。
async function mountTraining(){
  const res=await fetch('/local',{cache:'no-store'});
  if(!res.ok)throw new Error('无法读取训练表单，请刷新重试。');
  const doc=new DOMParser().parseFromString(await res.text(),'text/html');
  const root=$('iteration');
  $('trainingSource').append(doc.getElementById('loaded'));
  $('trainingForm').append(doc.getElementById('configPanel'));
  $('trialView').append(doc.getElementById('jobsPanel'));
  root.append(doc.getElementById('sampleDialog'),doc.getElementById('confirmation'));
  $('jobsHeading').textContent='本轮训练进度与新模型';
  $('cfgHeading').textContent='微调参数';
  $('preview').textContent='核对训练计划 →';
  return trainingWorkspace(root,{
    lock(active){trainingLock=active;lockSteps()},
    belongs(job){return job.config.parent===tag.replace(/^fp16-/,'')&&info.outputs.some(s=>s.id===job.dataset)},
    progress(list){
      jobs=list;
      $('jobsPanel').dataset.origin=tag;
      nextAction();
      $('trialGuide').hidden=!!jobs.length;
    },
    started(){switchTo('trial');say('已启动微调。进度自动更新，训练完成后可直接试用新模型。')},
    async tryModel(key){
      if(busy||trainingLock)return;
      await load(key,'check');
      if(tag===key){
        say('已切换到本地模型 '+key.slice(6,12)+'。请上传它没见过的新小票，开始下一轮核验。');
        window.scrollTo(0,0);
      }
    }
  });
}
async function renderSets(){
  const sets=info.outputs;
  const hasSet=sets.length>0;
  $('trainingForm').hidden=true;
  $('setGuide').hidden=hasSet;
  if(!hasSet)guideForReturn();
  if(!jobs.length){
    guide('trialGuide','还没有启动本轮训练',hasSet?'核对训练样本和参数，确认启动后在这里查看进度。':'先在挑选回流中完成复核并生成一份训练集。',hasSet?'去核对训练计划':'查看下一步',()=>switchTo('sets'));
  }else $('trialGuide').hidden=true;
  if($('jobsPanel'))$('jobsPanel').hidden=!jobs.length||$('jobsPanel').dataset.origin!==tag;
  if(!hasSet)return;
  if(!sets.some(s=>s.id===chosenSet))chosenSet=sets[0].id;
  $('roundSets').replaceChildren(...sets.map(s=>new Option(fmt(s.created)+' · 新增 '+s.added+' 张 · 共训练 '+s.train+' 张',s.id)));
  $('roundSets').value=chosenSet;
  $('roundSets').hidden=sets.length===1;
  const origin=tag;
  try{
    if(!trainer)trainer=await (loadingTrainer??=mountTraining());
    if(origin!==tag)return;
    $('trainingForm').hidden=false;
    if(step==='trial')await trainer.refresh();
    else await trainer.open(chosenSet,tag);
  }catch(e){loadingTrainer=null;say(e.message,true)}
}
$('roundSets').onchange=()=>{chosenSet=$('roundSets').value;renderSets()};
$('backToReturn').onclick=()=>{say();switchTo('return')};
const prelabels=prelabelPanel({$,node,api,path,say,lock,update,switchTo,paint,drawCrop,showZoom,
  editable,isError,types,states,beginBatch,stopped:()=>stopAfter,
  focusTicket(key){focusKey=key;say();switchTo('check')}});
step=stage();
load(new URLSearchParams(location.search).get('model'));
