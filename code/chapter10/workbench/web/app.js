const $=s=>document.querySelector(s);
const states={queued:'排队中',running:'执行中',pausing:'正在暂停',paused:'已暂停',cancelling:'正在取消',cancelled:'已取消',failed:'需要检查',needs_review:'结果待核对',completed:'已交付'};
const names={created:'加入任务队列',environment_ready:'工作空间就绪',tool_started:'调用工具',tool_returned:'工具返回',model_returned:'模型响应',completed:'完成交付',failed:'执行停止',delivery_check_failed:'交付检查未通过',user_action:'任务控制',recovered:'恢复检查点',snapshot_unavailable:'产物尚未打包',result_reused:'复用已保存结果',package_enriched:'随包检查已补齐'};
const example=`请为「周末放映室」制作一个有设计感的中文单页报名网站，保存为 output/index.html，可直接在浏览器使用。

活动资料：
名称：光影恰逢周末
地点：青禾街 12 号，二楼小放映室
场次：周六 14:00「城市漫游」；周六 19:00「夜色来信」；周日 15:00「山间的一天」
票价：免费预约，每场 20 个座位。
内容：先看一部独立短片，再用半小时交流各自喜欢的片段。

交付要求：
1. 包含活动介绍、三场放映卡片和报名表单，适配手机与桌面。
2. 表单填写姓名、邮箱并选择场次。缺少必填项时给出提示。
3. 提交后在页面显示姓名与所选场次的确认信息。明确这是本地演示，没有发送或远端保存报名。
4. 使用原创 CSS 图形呈现电影氛围，不使用外部图片、CDN、字体或网络接口。
5. 检查页面可以载入，并给出简短使用说明。`;
let selected=null,tab='preview',state=null,detail=null,viewKey='',polling=false,eventKey='',submissionKey=null;
function el(tag,cls,text){const n=document.createElement(tag);if(cls)n.className=cls;if(text!=null)n.textContent=text;return n}
async function api(path,body){const r=await fetch(path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});const v=await r.json();if(!r.ok)throw Error(v.error||'操作未完成');return v}
function toast(text){$('#toast').textContent=text;$('#toast').hidden=false;setTimeout(()=>$('#toast').hidden=true,5000)}
function modal(id){$(id).showModal()}
document.querySelectorAll('[data-close]').forEach(b=>b.onclick=()=>{if(b.closest('dialog').id==='model-dialog')guidedStart=false;b.closest('dialog').close()});
$('#help').onclick=()=>modal('#help-dialog');
function showHome(){selected=null;detail=null;viewKey='';$('#workspace').classList.remove('focus-mode');if(state)renderState();window.scrollTo(0,0)}
$('#home-button').onclick=showHome;
$('.brand').onclick=e=>{e.preventDefault();showHome()};
$('#sidebar-toggle').onclick=()=>{const closed=document.body.classList.toggle('sidebar-hidden');$('#sidebar-toggle').setAttribute('aria-expanded',String(!closed));$('#sidebar-toggle').setAttribute('aria-label',closed?'展开任务栏':'收起任务栏');$('#sidebar-toggle').title=closed?'展开任务栏':'收起任务栏'};
function fullscreenLabel(){const active=!!document.fullscreenElement||document.body.classList.contains('app-expanded');$('#fullscreen').setAttribute('aria-label',active?'退出全屏':'进入全屏');$('#fullscreen').title=active?'退出全屏':'进入全屏';$('#fullscreen').textContent=active?'↙':'⛶'}
$('#fullscreen').onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else if(document.body.classList.contains('app-expanded'))document.body.classList.remove('app-expanded');else if(document.documentElement.requestFullscreen)await document.documentElement.requestFullscreen();else throw Error('fullscreen unavailable')}catch{document.body.classList.add('app-expanded');toast('已展开工作空间；当前窗口不支持系统全屏，可用浏览器的 F11。')}fullscreenLabel()};
document.addEventListener('fullscreenchange',fullscreenLabel);
document.addEventListener('keydown',e=>{if(e.key==='Escape'){document.body.classList.remove('app-expanded');fullscreenLabel()}});
$('#model-button').onclick=()=>{const f=$('#model-form'),service=state?.model||detail?.task.service;if(service){f.elements.base.value=service.base;f.elements.model.value=service.model}modal('#model-dialog')};
let materialFiles=[];
function renderMaterials(){$('#material-count').textContent=materialFiles.length?materialFiles.length+' 份':'可选';const list=$('#material-list');list.replaceChildren(...materialFiles.map((file,index)=>{const row=el('div','material-row');const remove=el('button','text-button','移除');remove.type='button';remove.setAttribute('aria-label','移除 '+file.name);remove.onclick=()=>{materialFiles.splice(index,1);submissionKey=crypto.randomUUID();renderMaterials()};row.append(el('span','',file.name+' · '+(file.size/1000).toFixed(1)+' KB'),remove);return row}))}
$('#material-input').onchange=e=>{const files=[...materialFiles,...e.target.files];e.target.value='';const error=$('#task-form .form-error');
 if(files.length>10||files.some(f=>f.size>2000000)||files.reduce((n,f)=>n+f.size,0)>5000000){error.textContent='最多 10 份材料，单份上限 2 MB，合计上限 5 MB。';return}
 if(new Set(files.map(f=>f.name.toLocaleLowerCase())).size!==files.length){error.textContent='文件名不能重复，请先重命名。';return}
 materialFiles=files;submissionKey=crypto.randomUUID();error.textContent='';renderMaterials();
};
function encodeMaterial(file){return new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve({name:file.name,data:reader.result.split(',')[1]});reader.onerror=()=>reject(Error('无法读取材料：'+file.name));reader.readAsDataURL(file)})}
function fillTask(){const f=$('#task-form'),kind=f.elements.kind.value;f.elements.title.value=kind==='general'?'':kind==='code_repair'?'修复放映室预约余量':'周末放映室 · 报名网页';f.elements.prompt.value=kind==='general'?'':kind==='code_repair'?(state?.repair_brief||''):example;f.querySelector('.form-error').textContent='';submissionKey=crypto.randomUUID();
 const custom=kind==='general';$('#task-overview').hidden=custom;$('#task-requirements').open=custom;$('#task-materials').open=materialFiles.length>0;
 $('#task-dialog-title').textContent=custom?'交给它什么工作？':'从一项小任务开始';$('.task-dialog-head>p').textContent=custom?'写清目标和交付要求，让 Agent 动手完成。':'要求已经准备好，你也可以按自己的想法修改。';
 $('#requirements-label').textContent=custom?'任务内容':'查看或修改任务要求';
 $('#task-card-tag').textContent=kind==='code_repair'?'程序修复':'网页制作';$('#task-card-title').textContent=kind==='code_repair'?'修好预约余量':'周末放映室';
 $('#task-card-description').textContent=kind==='code_repair'?'找到剩余座位计算中的问题，修复程序并运行测试。':'把活动介绍、场次选择和报名表单，做成一页可以打开的网站。';
 $('#task-card-output').textContent=kind==='code_repair'?'Python 程序与修复说明':'报名网页与源文件';$('#task-overview').classList.toggle('repair-card',kind==='code_repair');
 f.elements.prompt.scrollTop=0;$('.task-dialog-body').scrollTop=0;
}
function newTask(){materialFiles=[];renderMaterials();$('#task-form').elements.kind.value='webpage';fillTask();modal('#task-dialog')}
$('#task-form').elements.kind.onchange=fillTask;
$('#task-form').addEventListener('input',e=>{submissionKey=crypto.randomUUID();if(['title','prompt'].includes(e.target.name)&&$('#task-form').elements.kind.value!=='general'){$('#task-card-tag').textContent='已修改要求';$('#task-card-description').textContent='将按你修改后的任务要求执行。展开下方内容可继续查看和调整。'}});
$('#task-form').addEventListener('invalid',e=>{if(e.target.closest('#task-requirements'))$('#task-requirements').open=true},true);
let guidedStart=false;
$('#model-dialog').addEventListener('cancel',()=>guidedStart=false);
function beginTask(){
 if(!state){toast('正在连接工作台，请稍后再试。');return}
 if(!state.runtime.available||!state.runtime.image_ready){modal('#environment-dialog');return}
 if(!state.model){guidedStart=true;$('#model-button').click();return}
 newTask();
}
$('#new-task').onclick=beginTask;
$('#start-example').onclick=beginTask;
$('#model-form').onsubmit=async e=>{e.preventDefault();const f=e.target,b=f.querySelector('[type=submit]');b.disabled=true;f.querySelector('.form-error').textContent='';try{await api('/api/model',Object.fromEntries(new FormData(f)));f.elements.key.value='';$('#model-dialog').close();toast('模型设置已保存；提交任务后开始调用');await refresh();if(guidedStart){guidedStart=false;newTask()}}catch(err){f.querySelector('.form-error').textContent=err.message}finally{b.disabled=false}};
$('#task-form').onsubmit=async e=>{e.preventDefault();const f=e.target,b=f.querySelector('[type=submit]');b.disabled=true;f.querySelector('.form-error').textContent='';try{const attachments=await Promise.all(materialFiles.map(encodeMaterial));const task=await api('/api/tasks',{...Object.fromEntries(new FormData(f)),attachments,request_key:submissionKey||(submissionKey=crypto.randomUUID())});selected=task.id;tab='desktop';viewKey='';$('#task-dialog').close();await refresh()}catch(err){f.querySelector('.form-error').textContent=err.message}finally{b.disabled=false}};
document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>{tab=b.dataset.tab;viewKey='';renderDetail()});
function renderState(){
 $('#slots').textContent=`${state.active} 执行 · ${state.inspections||0} 查看 / ${state.slots} 个位置`;$('#task-count').textContent=String(state.tasks.length).padStart(2,'0');
 $('#task-budget').textContent=`确认后调用模型 · 本任务最多 ${state.max_calls||32} 次请求`;
 const ready=state.runtime.available&&state.runtime.image_ready;$('#engine-dot').classList.toggle('ready',ready);$('#engine-name').textContent=ready?`${state.runtime.backend} · 已就绪`:state.runtime.available?'请先构建沙盒镜像':'Docker 尚未连接';
 $('#home-power').classList.toggle('ready',ready);$('#home-readiness').textContent=ready?'等待你的任务':'准备工作环境';
 $('#home-readiness-copy').textContent=ready?'任务开始后，这里将显示真实桌面':state.runtime.available?'构建沙盒镜像后即可开始':'先启动 Docker，再回来开始任务';
 $('#start-hint').textContent=ready?(state.model?'模型已连接 · 确认任务后开始调用':'先连接模型，再告诉它要做什么。'):'先准备沙盒，再开始你的第一项任务。';
 $('#page-location').textContent=selected?'任务现场':'工作台';$('#home-button').classList.toggle('selected',!selected);
 $('#model-button').replaceChildren(el('span','dot'+(state.model?' ready':'')),document.createTextNode(state.model?'模型已配置':'连接模型'));
 $('#tasks').replaceChildren(...state.tasks.map(t=>{const b=el('button','task-card'+(t.id===selected?' selected':''));b.append(el('b','',t.title),el('small','',states[t.status]||t.status));b.onclick=()=>{selected=t.id;tab='desktop';viewKey='';refresh()};return b}));
 $('#welcome').hidden=!!selected;$('#workspace').hidden=!selected;
 document.body.classList.toggle('has-task',!!selected);
}
function empty(title,text){const n=el('div','empty-view');n.append(el('div','empty-icon','▧'),el('h3','',title),el('p','',text));return n}
function computerView(url,t){
 const computer=el('div','computer'),top=el('div','computer-top'),screen=el('div','computer-screen');
 top.append(el('span','computer-led'+(url?' on':'')),el('b','','AGENT COMPUTER'),el('span','computer-id',t.id.slice(0,8).toUpperCase()));
 const expand=el('button','computer-expand',$('#workspace').classList.contains('focus-mode')?'退出大屏 ↙':'放大屏幕 ↗');
 expand.onclick=()=>{const on=$('#workspace').classList.toggle('focus-mode');expand.textContent=on?'退出大屏 ↙':'放大屏幕 ↗'};top.append(expand);
 if(url){const frame=el('iframe');frame.title='Docker 沙盒中的真实 Linux 桌面';frame.src=url;screen.append(frame)}
 else{const idle=el('div','computer-sleep');idle.append(el('div','sleep-mark','▧'),el('h3','',t.status==='queued'?'等待开机':t.status==='running'?'正在启动电脑':'电脑已休眠'),
  el('p','',t.status==='queued'?'执行位置空出来后，Agent 会在这里开始工作。':t.status==='running'?'正在准备独立的 Linux 桌面、浏览器和终端。':'文件与任务状态已保留。打开电脑查看现场，不会再次调用模型。'));
 if(['completed','paused','failed','needs_review','cancelled'].includes(t.status)){const open=el('button','power-button','⏻ 打开电脑');open.onclick=()=>action('open_desktop');idle.append(open)}screen.append(idle)}
 const bottom=el('div','computer-bottom');bottom.append(el('span','',url?(detail.desktop_expires?'查看现场 · 5 分钟后自动休眠':'LIVE · Agent 正在工作'):'独立工作空间 · 文件持续保留'),el('span','','Linux / Docker'));
 computer.append(top,screen,bottom);
 const dock=el('div','computer-dock');dock.append(el('span','','浏览器与终端都运行在当前沙盒中'));
 if(detail.desktop_expires){const close=el('button','','关闭电脑');close.onclick=()=>action('close_desktop');dock.append(close)}
 else if(url){const pause=el('button','','暂停 Agent');pause.disabled=t.status!=='running';pause.onclick=()=>action('pause');dock.append(pause)}
 const wrapper=el('div','computer-desk');wrapper.append(computer,el('div','computer-stand'),dock);return wrapper;
}
document.addEventListener('keydown',e=>{if(e.key==='Escape'){$('#workspace').classList.remove('focus-mode');const button=$('.computer-expand');if(button)button.textContent='放大屏幕 ↗'}});
const phases={queue:'等待执行位置',environment:'准备工作空间',model:'模型请求',tool:'工具执行',delivery:'交付检查',archive:'保存交付物',release:'释放计算资源'};
const outcomes={ok:'完成',error:'失败',unknown:'结束时间未知',running:'进行中',paused:'暂停',cancelled:'取消'};
function duration(seconds){return seconds==null?'未知':seconds<60?`${seconds.toFixed(1)} 秒`:`${Math.floor(seconds/60)} 分 ${(seconds%60).toFixed(0)} 秒`}
function timelineView(){
 const box=el('div','analysis-view'),data=detail.timeline;
 if(!data){box.append(el('p','','服务升级后可查看分阶段耗时；原任务和文件仍然保留。'));return box}
 box.append(el('h3','','这项任务的时间花在哪里？'));
 const summary=el('div','phase-grid');
 for(const [phase,seconds] of Object.entries(data.seconds_by_phase)){const card=el('div','phase-card');card.append(el('span','',phases[phase]),el('b','',duration(seconds)));summary.append(card)}box.append(summary);
 box.append(el('p','analysis-note','每次恢复单独计时；暂停期间不计入执行耗时。未确认结束的区间保留为未知，不推算消耗。'));
 if(data.legacy_partial)box.append(el('p','analysis-note','此任务缺少部分阶段的计时记录；旧任务只展示已保存的调用时间，0 不代表该阶段没有耗时。'));
 box.append(el('div','resource-strip',`沙盒限制：${data.limits.cpu} CPU · ${data.limits.memory_mb} MB 内存 · ${data.limits.pids} 进程/线程 · 外网关闭。此处为配置上限，不是实测占用。`));
 const check=detail.task.artifact?.check;
 if(check){const panel=el('div','acceptance');panel.append(el('b','',check.scope==='files_only'?(check.passed?'文件打包检查通过':'尚无非空交付文件'):(check.passed?'交付检查通过':'交付检查未通过')));
 if(detail.task.kind==='settlement')panel.append(el('p','',check.script_reproduces?'收入汇总与复算结果一致。请核对报告中的统计规则和排除项。':'未确认脚本能复算收入汇总。'));
 else panel.append(el('p','',check.scope==='files_only'?`${check.files} 份文件 · 内容与任务要求尚需你核对。`:check.tests!=null?`${check.tests} 项测试 · ${check.failures} 项失败 · ${check.errors} 项错误 · 使用说明${check.readme_present?'已提供':'缺失'}`:'网页已由 Chromium 检查载入；内容与交互需要继续体验。'));
 if(check.details){const d=el('details');d.append(el('summary','','查看检查输出'),el('pre','',typeof check.details==='string'?check.details:JSON.stringify(check.details,null,2)));panel.append(d)}box.append(panel)}
 const list=el('ol','trace-list');
 for(const interval of data.intervals){const row=el('li','trace-row '+interval.outcome);const heading=el('div','trace-heading');heading.append(el('b','',interval.name||phases[interval.phase]),el('span','',duration(interval.seconds)));row.append(heading,el('small','',new Date(interval.started*1000).toLocaleTimeString('zh-CN')+' · '+(outcomes[interval.outcome]||interval.outcome)));list.append(row)}box.append(list);
 return box;
}
async function action(kind){if(kind==='review'&&!confirm('请先核对已有文件和执行过程。继续后会将未确认操作标记为“效果未知”，不会自动重新执行这些操作。确认已经核对？'))return;try{await api(`/api/tasks/${selected}/${kind}`,{});await refresh()}catch(err){toast(err.message)}}
function renderDetail(){
 if(!detail||detail.task.id!==selected)return;const t=detail.task;
 $('#workspace').classList.toggle('desktop-mode',tab==='desktop');if(tab!=='desktop')$('#workspace').classList.remove('focus-mode');
 $('#view').classList.toggle('computer-view',tab==='desktop');
 $('#task-id').textContent='WORKSPACE / '+t.id.slice(0,8).toUpperCase();$('#task-title').textContent=t.title;$('#task-stage').textContent=t.stage;$('#task-status').textContent=states[t.status];$('#calls').textContent=t.budget?`${t.calls} / ${t.budget.max_calls}`:t.calls;$('#tokens').textContent=t.tokens.toLocaleString();
 $('#notice').hidden=!t.error&&!t.unknown_usage&&t.status!=='needs_review';$('#notice').textContent=[t.error,t.unknown_usage?`另有 ${t.unknown_usage} 次请求用量未知，未计入已知 token。`:'',t.status==='needs_review'?'服务中断时有操作尚未确认。请先核对现有产物，再允许任务继续。':''].filter(Boolean).join(' ');
 const actions=[];if(['queued','running'].includes(t.status))actions.push(['pause','暂停']);if(['paused','failed'].includes(t.status))actions.push(['resume','继续任务']);if(t.status==='needs_review')actions.push(['review','我已核对，允许继续']);if(!['completed','cancelled','cancelling'].includes(t.status))actions.push(['cancel','取消']);
 $('#task-actions').replaceChildren(...actions.map(([kind,text])=>{const b=el('button','',text);b.onclick=()=>action(kind);return b}));
 document.querySelectorAll('[data-tab]').forEach(b=>b.classList.toggle('selected',b.dataset.tab===tab));
 const files=t.artifact?.files||[];$('#download').hidden=!files.length;$('#download').href=`/api/tasks/${t.id}/download`;
 let url='';if(tab==='desktop'&&detail.endpoints.desktop)url=detail.endpoints.desktop+'/vnc.html?autoconnect=1&resize=scale&show_dot=1&view_only=1';
 if(tab==='preview'&&files.some(f=>f.path==='index.html'))url=`http://127.0.0.1:${state.preview_port}/task/${t.id}/index.html`;
 const key=[t.id,tab,url,t.status,files.length,t.artifact?.saved_at,tab==='timeline'?JSON.stringify(detail.timeline):''].join(':');
 if(key!==viewKey){const view=$('#view'),scroll=tab==='timeline'&&viewKey.startsWith(t.id+':timeline:')?view.scrollTop:0;viewKey=key;view.replaceChildren();
  if(tab==='desktop')view.append(computerView(url,t));
  else if(url){const frame=el('iframe');frame.title='当前任务的网页作品';frame.src=url;frame.setAttribute('sandbox','allow-scripts allow-forms');view.append(frame)}
  else if(tab==='timeline')view.append(timelineView());
  else if(tab==='brief'){view.append(el('div','brief',t.prompt));if(t.attachments?.length){const materials=el('div','file-list');materials.append(el('h3','','本次任务材料'));for(const f of t.attachments)materials.append(el('p','',f.name+' · '+(f.size/1000).toFixed(1)+' KB'));view.append(materials)}}
  else if(tab==='preview'&&['general','settlement'].includes(t.kind))view.append(empty('成果保存在交付文件中','打开“交付文件”阅读或下载报告、数据和代码，并按任务要求核对。包含 index.html 的成果还可以在这里预览。'));
  else if(tab==='preview'&&t.kind==='code_repair')view.append(empty('这次交付的是 Python 程序','打开“交付文件”查看修复后的代码，或在“运行分析”中查看七项功能检查。下载后可以继续修改并运行。'));
  else if(tab==='files'&&files.length){const list=el('div','file-list');for(const f of files){const row=el('div','file-row'),button=el('button','text-button',f.path);button.onclick=async()=>{try{const data=await api(`/api/tasks/${t.id}/file?path=${encodeURIComponent(f.path)}`);const back=el('button','text-button','← 返回交付文件');back.onclick=()=>{viewKey='';renderDetail()};const code=el('pre','brief',data.content),box=el('div','file-list');box.append(back,code);view.replaceChildren(box)}catch(err){toast(err.message)}};row.append(button,el('span','',`${(f.size/1024).toFixed(1)} KB`));list.append(row)}view.append(list)}
  else if(tab==='desktop')view.append(empty(t.status==='queued'?'等待一个执行位置':t.status==='running'?'正在准备独立桌面':'沙盒已停止，文件仍然保留',t.status==='completed'?'作品已经保存。切换到作品预览，体验并下载交付文件。':'任务运行时，这里会显示真实的 Linux 浏览器桌面。暂停会释放计算资源。'));
  else view.append(empty('作品会出现在这里','任务完成或暂停后，工作台会保存当前交付文件。你可以先切换到实时桌面，观察智能体的工作。'));
 view.scrollTop=scroll;
 }
 $('#view-caption').textContent=tab==='timeline'?'运行分析 · 来自实际保存的起止时间':tab==='desktop'?'真实桌面直播 · 默认只读观看 · 可放大屏幕':tab==='preview'?(['general','settlement'].includes(t.kind)?'自定义任务 · 请核对实际内容与交付要求':t.kind==='code_repair'?'程序任务 · 测试与源文件分别查看':'独立预览 · 自动检查仅确认网页可载入'):tab==='files'?(t.kind==='code_repair'?'沙盒交付文件 · _workbench 为平台随包检查':'交付目录 /workspace/output'):'任务素材保存在 /workspace/input/brief.txt';
 const nextEventKey=t.id+':'+(detail.events.at(-1)?.seq||0);
 if(nextEventKey!==eventKey){eventKey=nextEventKey;const opened=new Set([...document.querySelectorAll('#events details[open]')].map(d=>d.dataset.seq));
 const events=detail.events.slice(-40).reverse();$('#events').replaceChildren(...events.map(ev=>{const n=el('div','event');n.append(el('time','',new Date(ev.at*1000).toLocaleTimeString('zh-CN')),el('b','',names[ev.kind]||ev.kind));if(typeof ev.body==='string')n.append(el('p','',ev.body));else{if(ev.body.name)n.append(el('p','',ev.body.name+(ev.body.path?' · '+ev.body.path:'')));if(ev.body.text)n.append(el('p','',ev.body.text.slice(0,200)));const d=el('details');d.dataset.seq=String(ev.seq);d.open=opened.has(String(ev.seq));d.append(el('summary','','查看这一步'),el('pre','',JSON.stringify(ev.body,null,2)));n.append(d)}return n}));}
}
async function refresh(){if(polling)return;polling=true;try{state=await api('/api/state');renderState();if(selected){detail=await api(`/api/tasks/${selected}`);renderDetail()}}catch(err){$('#engine-name').textContent='工作台连接中断';$('#home-readiness').textContent='正在等待工作台';$('#home-readiness-copy').textContent='请确认本机服务仍在运行';$('#home-power').classList.remove('ready');$('#start-hint').textContent='请先启动本机工作台服务。';}finally{polling=false}}
refresh();setInterval(refresh,2500);
