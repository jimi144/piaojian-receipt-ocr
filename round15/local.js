'use strict';
// 本地导入与用户回流共用同一个样本选择器、参数校验、启动确认和进度面板。
export function trainingWorkspace(root, inline=null){
const $ = id => root.querySelector('#'+id);
const names = {both:'检测和识别',detector:'YOLO 检测',ocr:'OCR 识别'};
const fields = {detEpochs:['detector','epochs'],detBatch:['detector','batch'],detLR:['detector','lr0'],
  detSize:['detector','imgsz'],ocrEpochs:['ocr','epochs'],ocrBatch:['ocr','batch'],
  ocrLR:['ocr','learning_rate'],ocrSeed:['ocr','seed']};
let state, config, data, submitted, loading=false, busy=false, timer, revision=0;
let checked=new Set(), viewIndex=-1;
const el=(tag,txt,cls)=>{
  const e=document.createElement(tag);
  if(txt!=null)e.textContent=txt;
  if(cls)e.className=cls;
  return e;
};
function note(id,text,warn=false){
  $(id).hidden=!text;
  $(id).textContent=text||'';
  $(id).classList.toggle('warn',warn);
}
async function api(path,payload,title){
  const options={cache:'no-store'};
  if(payload!==undefined){
    const binary=payload instanceof Blob;
    options.method='POST';
    options.headers={'X-Receipt-Copy':'1','Content-Type':binary?'application/octet-stream':'application/json'};
    if(title)options.headers['X-Dataset-Name']=encodeURIComponent(title);
    options.body=binary?payload:JSON.stringify(payload);
  }
  let response;
  try{response=await fetch('/api/local/'+path,options)}
  catch(e){throw new Error('无法连接本机服务，请检查工作台是否开启。')}
  const result=await response.json().catch(()=>null);
  if(!response.ok||!result)throw new Error(result?.detail||'操作未完成，请检查文件或服务。');
  return result;
}
const parentTitle=id=>state?.parents.find(s=>s.id===id)?.title||id;
function listParents(values){
  const current=$('parent').value;
  state.parents=values;
  $('parent').replaceChildren(...values.map(s=>new Option(s.title,s.id)));
  if(values.some(s=>s.id===current))$('parent').value=current;
}
function listSources(){
  const select=$('source');
  const prev=select.value;
  select.replaceChildren(new Option('选择实验快照或最近导入的数据',''));
  for(const [items,title,prefix] of [[state.snapshots,'三轮实验快照','snapshot/'],[state.imports,'最近导入','data/']]){
    if(!items.length)continue;
    const group=el('optgroup');group.label=title;
    for(const s of items)group.append(new Option((s.title||s.name)+' · 训练 '+s.train+' / 验证 '+s.val,prefix+s.id));
    select.append(group);
  }
  if(prev)select.value=prev;
}
function setConfig(cfg,source){
  config=structuredClone(cfg);
  $('mode').value=config.mode;
  $('parent').value=data?.return_from?.tag||config.parent;
  for(const [id,[part,key]] of Object.entries(fields))$(id).value=config[part][key];
  $('configName').textContent=source||'支持 JSON、YAML，可分别导入检测和识别参数。';
  sync();
}
function getConfig(){
  const cfg=structuredClone(config);
  cfg.parent=$('parent').value;
  cfg.mode=$('mode').value;
  for(const [id,[part,key]] of Object.entries(fields)){
    if(!$(id).disabled)cfg[part][key]=$(id).valueAsNumber;
  }
  return cfg;
}
function sync(){
  const mode=$('mode').value;
  const actual=mode==='auto'?data?.mode||'both':mode;
  for(const [id,hide] of [['detPart',actual==='ocr'],['ocrPart',actual==='detector']]){
    $(id).hidden=hide;
    $(id).querySelectorAll('input').forEach(e=>e.disabled=hide);
  }
  let reason='';
  if(!state)reason='正在读取工作台…';
  else if(loading)reason='正在处理，请稍候…';
  else if(!data)reason='请先载入训练数据。';
  else if(!checked.size)reason='请至少勾选一张训练票。';
  else if(data.return_from&&!data.samples.some(r=>r.added&&checked.has(r.file)))reason='请至少选择一张本轮回流票。';
  else if(data.mode!=='both'&&actual!==data.mode)reason='这批标注支持'+names[data.mode]+'，请切换训练内容。';
  else if(busy)reason='当前有任务在运行，结束后可启动训练。';
  $('readiness').textContent=reason||names[actual]+' · 训练 '+checked.size+' 张 · 验证 '+data.val+' 张';
  $('preview').disabled=!!reason;
  $('params').disabled=!state||loading;
  $('parent').disabled=!!data?.return_from;
  for(const id of ['openConfig','choose'])$(id).disabled=loading||!state;
  if(inline){
    $('roundSets').disabled=loading||!state;
    inline.lock(loading);
    return;
  }
  for(const id of ['openFolder','openZip','source'])$(id).disabled=loading||!state;
  $('useSource').disabled=loading||!state||!$('source').value;
}
function counts(){
  $('countTrain').textContent=checked.size+' / '+data.train;
  $('totalSelected').textContent=$('split').value==='val'?'验证集只读，不参与训练。':'已选 '+checked.size+' / '+data.train+' 张训练票';
  sync();
}
async function loadData(request){
  if(loading)return;
  loading=true;sync();
  note('planMsg','');
  note('dataMsg','正在核验图片、标注和分区，请稍候…');
  try{
    const loaded=await request();
    data=loaded;
    checked=new Set(data.samples.filter(s=>s.split==='train').map(s=>s.file));
    if(!inline)$('dataGuide').hidden=true;
    $('loaded').hidden=false;
    $('countVal').textContent=data.val;
    $('countAll').textContent=data.samples.length;
    $('dataName').textContent=data.name;
    $('kind').textContent=names[data.mode];
    $('warnings').textContent=data.warnings.join(' ');
    $('warnings').hidden=!data.warnings.length;
    $('sourceLink').hidden=!data.return_from;
    if(data.return_from){
      $('parent').value=data.return_from.tag;
      $('mode').value='auto';
      const link=el('a','返回核验记录');
      link.href='/user-test?model='+(data.return_from.origin_tag||data.return_from.tag)+'#return';
      $('sourceLink').replaceChildren('从 '+parentTitle(data.return_from.tag)+' 继续微调。');
      if(!inline)$('sourceLink').append(link);
    }
    if(!inline&&!state.snapshots.some(s=>s.title===data.name)){
      state.imports=[{id:data.id,name:data.name,train:data.train,val:data.val},...state.imports.filter(x=>x.id!==data.id)];
      listSources();
      $('source').value='data/'+data.id;
    }
    note('dataMsg','');
    counts();
  }catch(e){note('dataMsg',e.message+(data?' 仍保留上次载入的数据。':''),true)}
  finally{loading=false;sync()}
}
function folderUpload(files){
  const rows=[],parts=[];
  let total=0;
  for(const f of files){
    const path=f.webkitRelativePath||f.name;
    const segments=path.split('/');
    if(segments.slice(1,-1).some(n=>/^(test|tests|testing|__macosx|runs|__pycache__|weights|models)$/i.test(n)||n.startsWith('.')))continue;
    if(f.name.startsWith('.')||!(/\.(jpg|jpeg|png|txt|yaml|yml)$/i.test(f.name)||f.name.toLowerCase()==='manifest.json'))continue;
    if(f.size>12*1024*1024)throw new Error('单文件超过 12 MB 上限 '+f.name);
    total+=f.size;
    if(total>2*1024**3||parts.length>=20000)throw new Error('单次导入最多 2 GB、20,000 个文件。');
    rows.push([path,f.size]);parts.push(f);
  }
  if(!parts.length)throw new Error('文件夹中没有图片和标注，请检查选择的目录。');
  return api('import/folder',new Blob([JSON.stringify(rows)+'\n',...parts]),rows[0][0].split('/')[0]);
}
function picker(button,id,fn){
  $(button).onclick=()=>$(id).click();
  $(id).onchange=()=>{
    const files=Array.from($(id).files);
    $(id).value='';
    if(files.length)fn(files);
  };
}
if(!inline){
picker('openFolder','folder',files=>loadData(()=>folderUpload(files)));
picker('openZip','zip',files=>loadData(()=>{
  if(files[0].size>2*1024**3)throw new Error('ZIP 最多 2 GB。');
  return api('import/zip',files[0],files[0].name);
}));
$('source').onchange=sync;
$('useSource').onclick=()=>loadData(()=>api($('source').value,$('source').value.startsWith('snapshot/')?{}:undefined));
}
$('mode').onchange=sync;
$('settings').oninput=()=>note('planMsg','');
$('reset').onclick=()=>{setConfig(state.config);note('cfgMsg','');note('planMsg','')};
picker('openConfig','configFile',async files=>{
  if(loading)return;
  const base=$('settings').checkValidity()?getConfig():structuredClone(config);
  loading=true;sync();
  note('cfgMsg','正在解析配置…');
  note('planMsg','');
  try{
    let cfg=base;
    const messages=[];
    for(const file of files){
      if(file.size>131072)throw new Error('单个配置文件最多 128 KB。');
      const result=await api('config',{text:await file.text(),base:cfg});
      cfg=result.config;
      messages.push(...result.warnings);
    }
    setConfig(cfg,'已导入 '+files.map(f=>f.name).join('、'));
    note('cfgMsg',messages.join(' '),true);
  }catch(e){note('cfgMsg',e.message+' 未应用这次导入。',true)}
  finally{loading=false;sync()}
});
$('export').onclick=()=>{
  if(!$('settings').reportValidity())return;
  const link=el('a');
  link.href=URL.createObjectURL(new Blob([JSON.stringify(getConfig(),null,2)+'\n'],{type:'application/json'}));
  link.download='receipt-training.json';
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
};
if(!inline)$('formats').onclick=()=>$('formatDialog').showModal();
for(const b of root.querySelectorAll('[data-close]'))b.onclick=()=>b.closest('dialog').close();
function visibleSamples(){
  const part=$('split').value, needle=$('filter').value.toLowerCase().trim();
  return data.samples.map((row,i)=>({row,i})).filter(({row})=>row.split===part&&
    (!needle||(row.name+' '+row.amount).toLowerCase().includes(needle)));
}
function showImage(i){
  viewIndex=i;
  const canvas=$('sampleImage');
  canvas.hidden=true;
  const info=$('sampleInfo');
  for(const e of $('sampleRows').children)e.classList.toggle('current',Number(e.dataset.index)===i);
  if(i<0){info.textContent='没有匹配的样本。';return}
  const sample=data.samples[i],pic=new Image();
  canvas.setAttribute('aria-label',sample.name+' 金额框');
  info.textContent='正在读取…';
  pic.onload=()=>{
    if(viewIndex!==i||!$('sampleDialog').open)return;
    const scale=Math.min(1,2000/Math.max(pic.width,pic.height));
    canvas.width=Math.round(pic.width*scale);
    canvas.height=Math.round(pic.height*scale);
    const ctx=canvas.getContext('2d');
    ctx.drawImage(pic,0,0,canvas.width,canvas.height);
    if(sample.box){
      const [left,top,right,bottom]=sample.box.map(n=>n*scale);
      ctx.strokeStyle='#e53224';ctx.lineWidth=Math.max(2,Math.max(canvas.width,canvas.height)/320);
      ctx.strokeRect(left,top,right-left,bottom-top);
    }
    canvas.hidden=false;
    info.textContent=sample.name+' · '+sample.width+' × '+sample.height+(sample.amount?' · 标注金额 '+sample.amount:'');
  };
  pic.onerror=()=>{if(viewIndex===i)info.textContent='未能读取图片，请重新导入。'};
  pic.src='/api/local/data/'+data.id+'/image/'+i;
}
function renderSamples(){
  const part=$('split').value;
  $('selectAll').hidden=$('clearAll').hidden=part==='val';
  $('selectNew').hidden=part==='val'||!data.return_from;
  const list=visibleSamples(),frag=document.createDocumentFragment();
  for(const {row,i} of list){
    const item=el('div');item.dataset.index=i;
    if(part==='train'){
      const mark=el('input');mark.type='checkbox';mark.checked=checked.has(row.file);
      mark.setAttribute('aria-label','用于训练 '+row.name);
      mark.onchange=()=>{if(mark.checked)checked.add(row.file);else checked.delete(row.file);counts()};
      item.append(mark);
    }
    const see=el('button',(row.added?'[新增] ':'')+row.name);see.type='button';see.title=row.name;
    see.onclick=()=>showImage(i);
    item.append(see);frag.append(item);
  }
  $('sampleRows').replaceChildren(frag);
  $('sampleRows').scrollTop=0;
  counts();
  showImage(list[0]?.i??-1);
}
$('choose').onclick=()=>{
  $('filter').value='';$('split').value='train';
  $('sampleDialog').showModal();renderSamples();
};
$('split').onchange=()=>{$('filter').value='';renderSamples()};
$('filter').oninput=renderSamples;
$('selectNew').onclick=()=>{
  if($('split').value!=='train'||!data.return_from)return;
  checked=new Set(data.samples.filter(s=>s.added&&s.split==='train').map(s=>s.file));
  $('filter').value='';renderSamples();
};
for(const id of ['selectAll','clearAll'])$(id).onclick=()=>{
  if($('split').value!=='train')return;
  for(const {row} of visibleSamples()){
    if(id==='selectAll')checked.add(row.file);
    else checked.delete(row.file);
  }
  renderSamples();
};
function summarize(p){
  const cfg=p.config;
  const lines=[['数据集',p.name],['已选样本','训练 '+p.train+' 张 · 验证 '+p.val+' 张'],
    ['起始模型',parentTitle(p.parent)],['训练内容',p.mode]];
  lines.push(['代码版本',p.code_id.slice(0,12)]);
  if(p.returned)lines.splice(2,0,['本轮回流',p.returned+' 张已复核 · 沿用 '+(p.train-p.returned)+' 张']);
  if(cfg.mode!=='ocr')lines.push(['YOLO',cfg.detector.epochs+' 轮 · 批量 '+cfg.detector.batch+' · '+cfg.detector.imgsz+' px']);
  if(cfg.mode!=='detector')lines.push(['OCR',cfg.ocr.epochs+' 轮 · 批量 '+cfg.ocr.batch]);
  $('summary').replaceChildren(...lines.map(([tag,value])=>{
    const row=el('p');row.append(el('span',tag),el('b',value));return row;
  }));
  $('finalCfg').textContent=JSON.stringify(cfg,null,2);
}
$('settings').onsubmit=async e=>{
  e.preventDefault();
  if($('preview').disabled||loading)return;
  const payload={dataset:data.id,selected:[...checked],config:getConfig()};
  loading=true;sync();
  note('planMsg','正在校验训练参数与起始模型…');
  try{
    const plan=await api('preview',payload);
    submitted={...payload,token:plan.token};
    summarize(plan);note('startMsg','');note('planMsg','');
    $('confirmation').querySelector('details').open=false;
    $('confirmation').showModal();
  }catch(err){note('planMsg',err.message,true)}
  finally{loading=false;sync()}
};
$('start').onclick=async()=>{
  if(!submitted||loading)return;
  loading=true;sync();
  $('start').disabled=true;
  $('confirmation').querySelector('[data-close]').disabled=true;
  note('startMsg','正在创建任务…');
  try{
    const job=await api('start',submitted);
    busy=true;submitted=null;
    $('confirmation').close();
    paintJobs([job,...state.jobs.filter(v=>v.id!==job.id)]);
    if(inline)inline.started();
    $('jobsPanel').scrollIntoView({behavior:'smooth',block:'start'});
    await refreshJobs();
  }catch(e){note('startMsg',e.message,true)}
  finally{
    loading=false;$('start').disabled=false;
    $('confirmation').querySelector('[data-close]').disabled=false;sync();
  }
};
$('confirmation').oncancel=e=>{if(loading)e.preventDefault()};
const files={model:'下载模型 ZIP',report:'验证结果',detector:'检测曲线 CSV',ocr:'识别曲线 CSV',
  config:'配置',manifest:'样本清单',log:'训练日志'};
function paintJobs(jobs){
  state.jobs=jobs;
  if(inline){
    jobs=jobs.filter(inline.belongs);
    inline.progress(jobs);
    $('jobsPanel').hidden=!jobs.length;
  }
  const target=$('jobs');
  if(!jobs.length){
    target.replaceChildren(el('p','还没有本地训练记录。确认启动后可在这里查看进度和下载模型。','lcHint'));
    return;
  }
  const group=document.createDocumentFragment();
  for(const j of jobs){
    const card=el('article',null,'lcJob');
    const bar=el('div',null,'lcBar');
    bar.append(el('h3',j.name),el('span',j.phase,'lcPill'+(['interrupted','failed'].includes(j.status)?' warn':'')));
    const cfg=j.config;
    const summary=[new Date(j.created).toLocaleString('zh-CN',{hour12:false}),parentTitle(cfg.parent),names[cfg.mode],
      '训练 '+j.train+' 张','验证 '+j.val+' 张'];
    if(j.returned)summary.push('本轮回流 '+j.returned+' 张');
    if(j.status==='done')summary.unshift('本地 '+j.id.slice(0,6));
    card.append(bar,el('p',summary.join(' · '),'lcHint'));
    if(j.status==='running'){
      const progress=el('progress');
      if(j.epochs){
        progress.max=j.epochs;progress.value=j.epoch;
        card.append(el('p','第 '+j.epoch+' / '+j.epochs+' 轮'+(j.loss!=null?' · 损失 '+j.loss:'')));
      }
      card.append(progress);
    }
    if(j.error)card.append(el('p',j.error,'lcNote warn'));
    if(j.metrics){
      const results=el('div',null,'lcMetrics');
      const terms={map50:'mAP@0.5',localized:'定位命中',missed:'漏检',crop_exact:'标注框金额正确',joint:'框和金额都对'};
      for(const [k,label] of Object.entries(terms)){
        const value=j.metrics[k];
        if(value==null)continue;
        const span=el('span',label+' '+(k==='map50'?(value*100).toFixed(1)+'%':value+' / '+j.val));
        if(k==='map50')span.title='用交并比 0.5 判定定位命中，综合不同置信度下的查准率与召回率。只评价金额框检测。';
        results.append(span);
      }
      card.append(results);
    }
    const links=el('div',null,'lcFiles');
    if(j.status==='done'){
      const test=el('a','试用这个模型 →','lcTry');
      test.href='/user-test?model=local-'+j.id;
      if(inline)test.onclick=e=>{e.preventDefault();inline.tryModel('local-'+j.id)};
      const gate=el('a','上线检查与轻量化');
      gate.href='/online?manage=local-'+j.id;
      links.append(test,gate);
    }
    for(const [key,label] of Object.entries(files)){
      if(j.status!=='done'&&!['config','log'].includes(key))continue;
      if((key==='detector'&&cfg.mode==='ocr')||(key==='ocr'&&cfg.mode==='detector'))continue;
      const a=el('a',label);
      a.href='/api/local/jobs/'+j.id+'/file/'+key;a.download='';
      links.append(a);
    }
    if(j.status==='running'){
      const stop=el('button','停止训练','light');
      stop.onclick=async()=>{
        if(!confirm('确定停止本次训练吗？已经完成的任务会保留。'))return;
        stop.disabled=true;
        try{await api('jobs/'+j.id+'/cancel',{});stop.textContent='正在停止…';await refreshJobs()}
        catch(e){note('connection',e.message,true);stop.disabled=false}
      };
      links.append(stop);
    }
    card.append(links);group.append(card);
  }
  target.replaceChildren(group);
}
function schedule(){
  clearTimeout(timer);
  if(busy||state?.jobs.some(j=>j.status==='running'))timer=setTimeout(refreshJobs,2000);
}
async function refreshJobs(){
  if(!state)return init();
  const ticket=++revision;
  try{
    const next=await api('jobs');
    if(ticket!==revision)return;
    busy=next.busy;
    if(JSON.stringify(state.parents)!==JSON.stringify(next.parents))listParents(next.parents);
    paintJobs(next.jobs);sync();
    note('connection','');
  }catch(e){note('connection',e.message,true)}
  finally{schedule()}
}
$('refresh').onclick=refreshJobs;
window.addEventListener('focus',()=>{if(state&&!loading)refreshJobs()});
async function init(){
  sync();
  try{
    state=await api('state');busy=state.busy;
    if(!inline)$('qa').hidden=!state.sandbox;
    listParents(state.parents);
    if(!inline)listSources();
    setConfig(state.config);paintJobs(state.jobs);
    schedule();note('connection','');
    if(inline)return;
    const query=new URLSearchParams(location.search);
    const parent=query.get('model'),dataset=query.get('dataset');
    if(parent){
      if(!state.parents.some(s=>s.id===parent))throw new Error('找不到指定模型，请重新选择。');
      $('parent').value=parent;
    }
    if(dataset){
      if(!/^[0-9a-f]{24}$/.test(dataset))throw new Error('回流数据集编号无效。');
      await loadData(()=>api('data/'+dataset));
    }
    if(location.hash==='#jobsPanel')$('jobsPanel').scrollIntoView();
  }catch(e){note('connection',e.message+' 请刷新页面重试。',true)}
}
if(!inline){init();return}
return {
  async open(id,origin){
    if(!state)await init();
    if(!state||loading)return;
    if(data?.id!==id){
      data=null;submitted=null;checked.clear();$('loaded').hidden=true;
      note('dataMsg','');note('cfgMsg','');note('planMsg','');setConfig(state.config);
      if(id)await loadData(async()=>{
        const next=await api('data/'+id);
        const from=next.return_from;
        if(!from||(from.origin_tag||from.tag)!==origin||from.tag!==origin.replace(/^fp16-/,''))throw new Error('这份训练集与当前模型不匹配，请重新选票。');
        return next;
      });
    }
    await refreshJobs();
  },
  refresh:refreshJobs
};
}
if(document.body.classList.contains('localPage'))trainingWorkspace(document);
