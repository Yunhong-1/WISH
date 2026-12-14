(() => {
  "use strict";
  const el = id => document.getElementById(id);
  const slots = ["pre_A", "mask_A", "pre_V", "mask_V"];
  const arms = {TACE: "TACE alone", TACE_ICI: "TACE plus ICIs and antiangiogenic agents"};
  const busy = ["queued", "preparing_masks", "generating", "postprocessing", "scoring"];
  const phases = {A:"Arterial", V:"Portal venous"};
  const sliceCount=144;
  const reviewable = ["images_ready", "awaiting_prognosis", "scoring", "complete"];
  const labels = {
    age:"Age", tbil:"Total bilirubin", sodium:"Sodium",
    alt:"Alanine aminotransferase (ALT)", ast:"Aspartate aminotransferase (AST)",
    ggt:"Gamma-glutamyl transferase (GGT)", alp:"Alkaline phosphatase (ALP)",
    albumin:"Albumin", bun:"Blood urea nitrogen (BUN)", creatinine:"Creatinine", pt:"Prothrombin time (PT)",
    inr:"International normalized ratio (INR)", hs_crp:"High-sensitivity C-reactive protein (hs-CRP)",
    haemoglobin:"Haemoglobin", platelets:"Platelet count", nlr:"Neutrophil-to-lymphocyte ratio (NLR)",
    monocytes:"Monocyte count", afp:"Alpha-fetoprotein (AFP)", cea:"Carcinoembryonic antigen (CEA)",
    ca19_9:"Carbohydrate antigen 19-9 (CA19-9)", sex:"Sex",
    ecog:"Eastern Cooperative Oncology Group performance status (ECOG PS)",
    aetiology:"Aetiology", bclc:"Barcelona Clinic Liver Cancer (BCLC) stage",
    pvtt:"Portal vein tumour thrombus", ascites:"Ascites", child_pugh:"Child–Pugh class"
  };
  const groups = [
    ["Patient characteristics", ["age","sex","ecog","aetiology","bclc","pvtt","ascites","child_pugh"]],
    ["Laboratory measurements", ["tbil","sodium","alt","ast","ggt","alp","albumin","bun","creatinine","pt","inr","hs_crp","haemoglobin","platelets","nlr","monocytes","afp","cea","ca19_9"]]
  ];
  const units = {"umol/L":"µmol l⁻¹","mmol/L":"mmol l⁻¹","U/L":"U l⁻¹","g/L":"g l⁻¹","mg/L":"mg l⁻¹",
    "10^9/L":"10⁹ l⁻¹","ng/mL":"ng ml⁻¹","U/mL":"U ml⁻¹",ratio:""};
  const categories = {
    sex:{female:"Female",male:"Male"},
    ecog:{"0":"0 · Unrestricted activity","1":"1 · Ambulatory, able to perform light work"},
    aetiology:{hbv:"Hepatitis B virus (HBV) infection",other:"Other aetiology"},
    bclc:{a:"A (early)",b:"B (intermediate)",c:"C (advanced)"},
    pvtt:{absent:"Absent","vp1-2":"Vp1–2"},
    ascites:{absent:"Absent",mild:"Mild","moderate-to-severe":"Moderate-to-severe"},
    child_pugh:{a:"A (5–6 points)",b:"B (7–9 points)"}
  };
  let config, job, timer, uploading = false;
  const remote=window.wishReview;
  const reportedDiagnostics=new Map();
  let checkedFrame=null;
  function reportDiagnostic(event,id=job?.id) {
    if (!remote?.diagnostic) return;
    const key=(id || "draft")+"/"+event;
    const now=Date.now();
    if (now-(reportedDiagnostics.get(key) || 0)<90000) return;
    reportedDiagnostics.set(key,now);
    setTimeout(()=>remote.diagnostic(event,id),0);
  }
  let previewCase, sliceTimer, slicePointer, pendingSlice, frameShown, loadingSlice=false;
  const sliceCache=new Map();
  let slicePreload, sliceReviewReady=false, scrollToSliceReview=false;
  let fileTransfer, submittingClinical=false;
  let progressKey, progressStarted, progressTimer;
  const generationProgress={
    queued:"Waiting for the GPU…",
    preparing_masks:"Preparing lesion masks…",
    postprocessing:"Preparing CT images…"
  };
  const gpuProgress={
    sending:"Sending CT inputs to the GPU server…",
    running:"Generating virtual CT…",
    receiving:"Receiving virtual CT from the GPU server…"
  };
  const clinicalProgress={
    queued:"Waiting to compare treatment options…",
    preparing:"Preparing images for treatment comparison…",
    sending:"Sending images for treatment comparison…",
    running:"Preparing images for treatment comparison…",
    receiving:"Receiving images for treatment comparison…",
    score_sending:"Sending images for RMST calculation…",
    score_running:"Calculating survival curves and RMST…",
    score_receiving:"Receiving treatment comparison results…",
    scoring:"Calculating survival curves and RMST…"
  };
  const urlAtEntry = new URL(location.href);
  let source = urlAtEntry.searchParams.get("source")==="upload" ? "upload" : "prepared";
  let catalog = [], catalogLoading=Boolean(remote), connecting=true, caseLoadingTimer;
  function updateFileName(slot) {
    const file=el(slot).files[0];
    const saved=source==="upload" && job?.files.includes(slot);
    const name=file?.name || (saved ? "Saved on server" : "No file selected");
    el(slot+"-name").textContent=name;
    el(slot+"-name").title=file?.name || "";
  }
  function preset() {
    const id=el("prepared-case").value;
    return config?.prepared_cases?.find(item=>item.id===id) || catalog.find(item=>item.id===id);
  }
  function fillCases(ids) {
    const select=el("prepared-case"), saved=select.value;
    select.replaceChildren(new Option("Select a prepared case…",""));
    for(const id of ids) {
      select.add(new Option(id,id));
    }
    if(ids.includes(saved)) select.value=saved;
  }
  function runAddress() {
    const url = new URL(location.href);
    url.searchParams.set("source",source);
    if (job) url.searchParams.set("run",job.id); else url.searchParams.delete("run");
    if (!job) url.hash="";
    history.replaceState(null,"",url);
  }
  function sourceView(editable) {
    const prepared=source==="prepared", item=prepared ? preset() : null;
    const locked=uploading || busy.includes(job?.stage) ||
      (reviewable.includes(job?.stage) && !sliceReviewReady);
    el("upload-form").classList.toggle("prepared-layout",prepared);
    el("prepared-panel").hidden=!prepared;
    el("upload-panel").hidden=prepared;
    for (const radio of document.querySelectorAll("input[name=source]")) {
      radio.checked=radio.value===source;
      radio.disabled=locked;
    }
    el("prepared-case").disabled=!prepared || locked;
    el("baseline-preview").hidden=!item;
    const cached=remote && item && catalog.find(entry=>entry.id===item.id)?.preview;
    if(cached) {
      previewCase=item.id;
      for(const p of Object.keys(phases)) {
        if(el("baseline-"+p).getAttribute("src")!==cached[p]) el("baseline-"+p).src=cached[p];
      }
    } else if(remote && !catalogLoading && item?.id!==previewCase) {
      previewCase=item?.id;
      for(const p of Object.keys(phases)) el("baseline-"+p).removeAttribute("src");
      if(item) remote.command({op:"preview",case:item.id}).then(images=>{
        if(previewCase===item.id) for(const p of Object.keys(phases)) el("baseline-"+p).src=images[p];
      }).catch(e=>notice("job-feedback",e.message,true));
    }
    if (item) {
      el("reference-arm").value=item.reference_arm;
      for (const ph of Object.keys(phases)) {
        const src="/api/prepared/"+encodeURIComponent(item.id)+"/preview/"+ph;
        if (!remote && el("baseline-"+ph).getAttribute("src")!==src) el("baseline-"+ph).src=src;
      }
    }
    el("reference-arm").disabled=prepared || !editable || uploading;
    el("regimen-panel").hidden=prepared && !item;
    el("upload-submit").textContent=prepared ? "Generate virtual CT" : "Upload and generate";
    el("upload-submit").disabled=!config || !editable || uploading || (prepared && !item) || !el("baseline-note").value.trim();
    el("upload-submit").hidden=!editable && !!job;
    updateCaseLoading();
  }
  function updateCaseLoading() {
    clearTimeout(caseLoadingTimer);
    const selected=source==="prepared" && el("prepared-case").value && (!job || job.stage==="input");
    const images=Object.keys(phases).map(p=>el("baseline-"+p));
    const loading=selected && ((connecting || catalogLoading) && !preset() ||
      images.some(img=>img.hasAttribute("src") && !img.complete));
    const message=loading ? "Loading case…" : selected && connecting ? "Connecting to inference…" : "";
    if (!message || !el("case-loading").hidden) {
      notice("case-loading",message);
    } else {
      caseLoadingTimer=setTimeout(()=>notice("case-loading",message),700);
    }
  }
  function notice(id, text, error=false) {
    const node=el(id); node.textContent=text; node.hidden=!text; node.classList.toggle("error",error);
  }
  function clinicalReady(showReview) {
    return showReview || Boolean(job?.clinical || job?.result);
  }
  function updateWorkflow(showReview) {
    const node=el("workflow-progress"), status=el("progress-status"), bar=el("progress-bar");
    const stage=job?.stage, phase=job?.work_phase;
    const showClinical=reviewable.includes(stage) && clinicalReady(showReview);
    let message, value, duration;
    if (reviewable.includes(stage)) {
      if (!showClinical) {
        message="Loading CT slices…";
        if (sliceCache.size) value=100*sliceCache.size/sliceCount;
      } else if (submittingClinical) {
        message="Submitting clinical variables…";
      } else if (stage==="scoring") {
        message=clinicalProgress[phase] || clinicalProgress.preparing;
        if (phase==="running") duration=420;
        if (phase==="scoring" || phase==="score_running") duration=75;
      } else if (stage==="complete" && job.result) {
        message="Treatment comparison ready.";
        value=100;
      } else if (phase==="failed" || stage==="awaiting_prognosis") {
        message="Treatment comparison can be retried.";
        value=null;
      } else {
        message="CT ready. Review the clinical variables to continue.";
        value=100;
      }
    } else if (stage==="generating") {
      message=gpuProgress[phase] || gpuProgress.running;
      if (!phase || phase==="running") duration=420;
    } else if (generationProgress[stage]) {
      message=generationProgress[stage];
    } else if (uploading) {
      if (fileTransfer) {
        const {done,total}=fileTransfer;
        value=100*done/total;
        message="Uploading and validating CT inputs ("+done+" of "+total+")…";
      } else {
        message=job ? "Submitting the case for CT generation…" : "Preparing the case…";
      }
    }
    node.hidden=!message;
    bar.hidden=value===null;
    const key=message && [job?.id,stage,phase,message].join("/");
    if (progressKey!==key) {
      progressKey=key;
      progressStarted=performance.now();
      clearInterval(progressTimer);
      progressTimer=null;
    }
    if (!message) return;
    const destination=el(showClinical ? "clinical-progress" : "imaging-progress");
    if (node.parentElement!==destination) destination.append(node);
    if (status.textContent!==message) {
      status.textContent=message;
      bar.setAttribute("aria-valuetext",message);
    }
    if (duration) {
      const draw=()=>{
        const seconds=(performance.now()-progressStarted)/1000;
        bar.value=89*(1-Math.exp(-seconds/duration*3));
      };
      draw();
      if (progressTimer===null) progressTimer=setInterval(draw,500);
    } else if (typeof value==="number") {
      bar.value=value;
    } else {
      bar.removeAttribute("value");
    }
  }
  async function api(url, options={}) {
    if(remote) return remote.api(url,options);
    const response=await fetch("/api/"+url, {cache:"no-store", ...options});
    const data=await response.json().catch(()=>({}));
    if (!response.ok) {
      const err=new Error(typeof data.detail==="string" ? data.detail : "The service could not complete this request.");
      err.status=response.status; throw err;
    }
    return data;
  }
  function clinicalFields(schema) {
    for (const [title,keys] of groups) {
      const fieldset=document.createElement("fieldset"), legend=document.createElement("legend"), grid=document.createElement("div");
      legend.textContent=title; grid.className="field-grid";
      for (const key of keys) {
        const label=document.createElement("label"), caption=document.createElement("span");
        const fieldName=labels[key].match(/^(.*) (\([^()]+\))(.*)$/);
        if (fieldName) {
          const abbreviation=document.createElement("span");
          abbreviation.className="field-abbreviation";
          abbreviation.textContent=fieldName[2];
          caption.append(fieldName[1]+" ",abbreviation,fieldName[3]);
        } else {
          caption.textContent=labels[key];
        }
        label.append(caption);
        const choices=schema.categorical[key];
        const input=document.createElement(choices ? "select" : "input");
        if (choices) {
          input.add(new Option("Select…",""));
          for (const [value,text] of Object.entries(categories[key])) {
            if (choices.includes(value)) input.add(new Option(text,value));
          }
        } else {
          input.type="number"; input.step="any";
          const rawUnit=schema.continuous[key], displayUnit=units[rawUnit] ?? rawUnit;
          if (displayUnit) {
            const unit=document.createElement("small");
            unit.textContent="("+displayUnit+")";
            caption.append(" ",unit);
          }
        }
        input.name=key; input.required=true; label.append(input); grid.append(label);
      }
      fieldset.append(legend,grid); el("clinical-fields").append(fieldset);
    }
  }
  function phasePanels() {
    for (const [phase,title] of Object.entries(phases)) {
      const panel=el("phase-template").content.firstElementChild.cloneNode(true);
      panel.dataset.phase=phase;
      const heading=panel.querySelector("h3");
      heading.id="phase-"+phase; heading.textContent=title+" phase";
      panel.setAttribute("aria-labelledby",heading.id);
      for (const image of panel.querySelectorAll("img")) {
        const arm=image.dataset.arm;
        const kind={pre:"pretreatment CT",observed:"observed post-treatment CT",difference:"absolute difference between virtual CTs"};
        image.alt=title+" axial "+(kind[arm] || "virtual CT for "+arms[arm]);
        const link=image.parentElement.querySelector("a");
        if (link) link.setAttribute("aria-label","Download "+title.toLowerCase()+" "+arms[arm]+" enhanced NIfTI");
      }
      el("phase-panels").append(panel);
    }
  }
  function updatePhaseVisibility() {
    const selected=el("phase").value;
    for (const panel of el("phase-panels").children) {
      panel.hidden=selected!=="both" && selected!==panel.dataset.phase;
    }
  }
  function showSlice(id,z,frames) {
    const base="/api/jobs/"+id;
    for (const panel of el("phase-panels").children) {
      const phase=panel.dataset.phase;
      const grid=panel.querySelector(".scan-grid");
      const received=grid.querySelector('img[data-arm="'+job.reference_arm+'"]')?.parentElement;
      const firstTreatment=grid.querySelector('img[data-arm^="TACE"]').parentElement;
      if (received && received!==firstTreatment) grid.insertBefore(received,firstTreatment);
      for (const image of panel.querySelectorAll("img")) {
        const arm=image.dataset.arm;
        if (arm==="observed") {
          image.parentElement.hidden=!(job.source==="prepared" && preset()?.has_followup && job.reference_arm);
        } else if (arm==="difference") {
          image.parentElement.hidden=!job.reference_arm;
        }
        if (image.parentElement.hidden) {image.removeAttribute("src");continue;}
        const views={pre:"pre/TACE",observed:"observed/"+job.reference_arm,difference:"difference/"+job.reference_arm};
        const view=views[arm] || "detail/"+arm;
        if(remote && !frames[phase][arm]) { image.removeAttribute("src");continue; }
        image.src=remote ? frames[phase][arm] : base+"/slices/"+view+"/"+phase+"/"+z;
        const link=image.parentElement.querySelector("a");
        if (link && !remote) link.href=base+"/volumes/detail/"+arm+"/"+phase;
        if (link && remote) {
          link.href="#download";
          link.onclick=async event=>{
            event.preventDefault();
            try {
              const blob=await remote.command({op:"download",job:id,arm,phase});
              const a=document.createElement("a");a.href=URL.createObjectURL(blob);
              a.download="WISH_virtual_CT_"+arm+"_"+phase+".nii.gz";a.click();
              setTimeout(()=>URL.revokeObjectURL(a.href),60000);
            } catch(e){notice("job-feedback",e.message,true);}
          };
        }
      }
    }
    frameShown=id+"/"+z;
    el("slice-number").textContent=(z+1)+" of "+sliceCount;
    el("phase-panels").setAttribute("aria-busy","false");
    checkDisplayedFrame(id);
  }
  function checkDisplayedFrame(id) {
    if (!remote || !sliceReviewReady || !frameShown || checkedFrame===id) return;
    checkedFrame=id;
    const frame=frameShown;
    const images=[...el("phase-panels").querySelectorAll('img[data-arm^="TACE"]')];
    Promise.all(images.map(image=>image.decode())).then(()=>{
      if (job?.id===id && !el("review").hidden) reportDiagnostic("ct_displayed",id);
    }).catch(()=>{
      if (job?.id!==id) return;
      checkedFrame=null;
      if (frame===frameShown) reportDiagnostic("ct_display_failed",id);
      else checkDisplayedFrame(id);
    });
  }
  function matchesSlice({id,z}) {
    return job?.id===id && reviewable.includes(job.stage) && Number(el("slice").value)===z+1;
  }
  function rememberSlice(id,z,frames) {
    sliceCache.set(id+"/"+z,frames);
  }
  function resetSlicePreload() {
    slicePreload?.controller.abort();
    clearTimeout(slicePreload?.revealTimer);
    slicePreload=null;
    sliceCache.clear();
    sliceReviewReady=false;
    scrollToSliceReview=false;
    checkedFrame=null;
  }
  function revealSliceReview(id) {
    if (job?.id!==id || !reviewable.includes(job.stage) || sliceReviewReady) return;
    clearTimeout(slicePreload?.revealTimer);
    sliceReviewReady=true;
    render(job);
    checkDisplayedFrame(id);
    if (scrollToSliceReview) el("review").scrollIntoView({block:"start"});
    scrollToSliceReview=false;
  }
  async function downloadSlicePack(pack,signal) {
    const until=Date.now()+180000;
    while (!signal.aborted && Date.now()<until) {
      const frames=await remote.readSlicePack(pack,signal).catch(()=>null);
      if (frames?.length===pack.last-pack.first+1) return frames;
      if (!signal.aborted) await new Promise(resolve=>setTimeout(resolve,2800));
    }
    return null;
  }
  async function loadSlicePacks(preload) {
    const {id,controller}=preload;
    const signal=controller.signal;
    preload.active++;
    try {
      while (!signal.aborted && preload.pending.length) {
        const pack=preload.pending.shift();
        const frames=await downloadSlicePack(pack,signal);
        if (signal.aborted || job?.id!==id) return;
        preload.scheduled.delete(pack.name);
        if (frames) {
          frames.forEach((slice,index)=>rememberSlice(id,pack.first+index,slice));
          if (!sliceReviewReady) updateWorkflow(false);
          const z=Number(el("slice").value)-1;
          if (slicePointer===undefined && z>=pack.first && z<=pack.last && matchesSlice({id,z}) && frameShown!==id+"/"+z) {
            pendingSlice=null;
            showSlice(id,z,frames[z-pack.first]);
          }
        }
        if (sliceCache.size===sliceCount || !preload.scheduled.size) revealSliceReview(id);
      }
    } finally {
      preload.active--;
    }
  }
  function prefetchSlices(id,packs) {
    if (!slicePreload) {
      slicePreload={id,controller:new AbortController(),active:0,pending:[],scheduled:new Set()};
      slicePreload.revealTimer=setTimeout(()=>revealSliceReview(id),180000);
    }
    const preload=slicePreload;
    for (const pack of packs) {
      if (preload.scheduled.has(pack.name)) continue;
      let firstMissing=pack.first;
      while (firstMissing<=pack.last && sliceCache.has(id+"/"+firstMissing)) firstMissing++;
      if (firstMissing>pack.last) continue;
      preload.scheduled.add(pack.name);
      preload.pending.push(pack);
    }
    while (preload.active<2 && preload.pending.length) loadSlicePacks(preload);
    if (!preload.scheduled.size) revealSliceReview(id);
  }
  async function loadSlices() {
    if (loadingSlice) return;
    loadingSlice=true;
    try {
      while (pendingSlice) {
        const request=pendingSlice;
        pendingSlice=null;
        if (!matchesSlice(request)) continue;
        const {id,z}=request;
        try {
          const key=id+"/"+z;
          let frames=sliceCache.get(key);
          let packs;
          if (!frames) {
            const reply=await remote.command({op:"frame",job:id,slice:z,prefetch:"all"});
            if (job?.id!==id || !reviewable.includes(job.stage)) continue;
            frames=reply.frames || reply;
            packs=reply.packs || [];
            rememberSlice(id,z,frames);
          }
          if (matchesSlice(request)) showSlice(id,z,frames);
          if (packs?.length) prefetchSlices(id,packs);
          else if (packs) revealSliceReview(id);
        } catch(e) {
          if (matchesSlice(request)) {
            reportDiagnostic("ct_display_failed",id);
            revealSliceReview(id);
            el("phase-panels").setAttribute("aria-busy","false");
            notice("job-feedback",e.message,true);
          }
        }
      }
    } finally {
      loadingSlice=false;
    }
  }
  function refreshSlices() {
    if (!job || !reviewable.includes(job.stage)) return;
    const id=job.id, z=Number(el("slice").value)-1;
    const cached=sliceCache.get(id+"/"+z);
    if (!remote || cached) {
      pendingSlice=null;
      showSlice(id,z,cached);
      if (!remote && !sliceReviewReady) {
        const images=Array.from(el("phase-panels").querySelectorAll("img[src]"));
        Promise.allSettled(images.map(img=>img.decode())).then(()=>revealSliceReview(id));
      }
      return;
    }
    pendingSlice={id,z};
    el("phase-panels").setAttribute("aria-busy","true");
    loadSlices();
  }
  let plottedResult=null;
  function drawSurvival() {
    const plot=el("survival-plot"), curves=plottedResult?.survival_curves;
    if (!curves || !plot.clientWidth) return;
    const w=plot.clientWidth,h=plot.clientHeight,ratio=window.devicePixelRatio || 1;
    plot.width=Math.round(w*ratio); plot.height=Math.round(h*ratio);
    const ctx=plot.getContext("2d"); ctx.setTransform(ratio,0,0,ratio,0,0);
    const left=51, right=w-12, top=10, bottom=h-41, horizon=plottedResult.horizon_months;
    const x=t=>left+t*(right-left)/horizon, y=s=>bottom-s*(bottom-top);
    ctx.font="12px Arial, sans-serif"; ctx.lineWidth=1;
    for (const p of [0,.25,.5,.75,1]) {
      ctx.strokeStyle="#e0e6e9"; ctx.beginPath(); ctx.moveTo(left,y(p)); ctx.lineTo(right,y(p)); ctx.stroke();
      ctx.textAlign="right"; ctx.fillStyle="#48555b"; ctx.fillText(p.toFixed(2),left-6,y(p)+4);
    }
    ctx.textAlign="center";
    for (let t=0;t<=horizon;t+=6) {
      ctx.strokeStyle="#edf0f1"; ctx.beginPath();ctx.moveTo(x(t),top);ctx.lineTo(x(t),bottom);ctx.stroke();
      ctx.fillText(String(t),x(t),bottom+17);
    }
    ctx.fillText("Time (months)",(left+right)/2,h-3);
    ctx.save();ctx.translate(12,(bottom+top)/2);ctx.rotate(-Math.PI/2);
    ctx.fillText("Survival probability",0,0);ctx.restore();
    for (const [arm,color] of [["TACE","#cc6419"],["TACE_ICI","#13799c"]]) {
      const curve=curves[arm];
      ctx.strokeStyle=color;ctx.lineWidth=2.25;ctx.beginPath();ctx.moveTo(x(0),y(curve.survival[0]));
      for (const segment of smoothSurvivalSegments(curve,horizon)) {
        const {from,to,controls}=segment, third=(to-from)/3;
        ctx.bezierCurveTo(x(from+third),y(controls[1]),x(to-third),y(controls[2]),x(to),y(controls[3]));
      }
      ctx.lineTo(x(horizon),y(curve.survival.at(-1)));
      ctx.stroke();
    }
  }
  new ResizeObserver(drawSurvival).observe(el("survival-plot"));
  function signedMonths(value) {
    const rounded=Number(value.toFixed(2));
    return (rounded>0 ? "+" : "")+rounded.toFixed(2);
  }
  function resultView(result) {
    el("result").hidden=!result;
    plottedResult=result;
    if (!result) return;
    el("survival-panel").hidden=!result.survival_curves;
    if (result.survival_curves) drawSurvival();
    const a=result.rmst_months.TACE, b=result.rmst_months.TACE_ICI;
    el("rmst-tace").textContent=a.toFixed(2); el("rmst-combo").textContent=b.toFixed(2);
    const referenceRole=job.source==="prepared" ? "Received" : "Planned";
    for (const [arm, id] of [["TACE", "rmst-tace-treatment"], ["TACE_ICI", "rmst-combo-treatment"]]) {
      const role=arm===job.reference_arm ? referenceRole : "Alternative";
      el(id).textContent=Object.hasOwn(arms, job.reference_arm) ? role+": "+arms[arm] : arms[arm];
    }
    const delta=result.delta_alternative_minus_received;
    el("delta").hidden=!Number.isFinite(delta);
    if (Number.isFinite(delta)) {
      el("rmst-delta-label").textContent="Alternative − "+referenceRole.toLowerCase();
      el("rmst-delta").textContent=signedMonths(delta);
    }
    el("recommended-treatment").textContent=a===b ? "No preference (equal RMST)" : arms[b>a ? "TACE_ICI" : "TACE"];
    el("support-note").hidden=!result.outside_calibration;
  }
  function schedule(id, delay=1800) {
    clearTimeout(timer);
    timer=setTimeout(async()=>{
      if (job?.id!==id) return;
      try {const next=await api("jobs/"+id); if (job?.id===id) render(next);}
      catch (err) {
        if (job?.id!==id) return;
        reportDiagnostic("status_failed",id);
        notice(job.stage==="scoring" ? "score-feedback" : "job-feedback",err.message,true);
        if (err.status!==404) schedule(id,4500);
      }
    },delay);
  }
  function render(next) {
    clearTimeout(timer);
    const previous=job; job=next;
    const stage=job?.stage, hasImages=reviewable.includes(stage);
    const openingImages=hasImages && (previous?.id!==job.id || !reviewable.includes(previous?.stage));
    if (previous?.id!==job?.id || !hasImages) {
      clearTimeout(sliceTimer);
      pendingSlice=null;
      frameShown=null;
      resetSlicePreload();
      el("phase-panels").setAttribute("aria-busy","false");
    }
    const loadingReview=hasImages && !sliceReviewReady;
    const showReview=hasImages && !loadingReview;
    const showClinical=hasImages && clinicalReady(showReview);
    const editable=!job || ["input","waiting_model","interrupted"].includes(stage);
    if (job) source=job.source==="prepared" ? "prepared" : "upload";
    if (job?.prepared_case) el("prepared-case").value=job.prepared_case;
    if (previous?.id!==job?.id && job?.reference_arm) el("reference-arm").value=job.reference_arm;
    el("baseline-note").disabled=!editable || uploading;
    if (previous?.id!==job?.id && job) {
      if (typeof job.baseline_note==="string") el("baseline-note").value=job.baseline_note;
      else if (!previous && !uploading && job.prepared_case) el("baseline-note").value=preset()?.treatment_description || "";
    }
    sourceView(editable);
    for (const slot of slots) {
      el(slot).disabled=source!=="upload" || !editable || uploading;
      el(slot).required=source==="upload" && !job?.files.includes(slot);
      updateFileName(slot);
    }
    runAddress();
    el("new-case").hidden=!job || uploading || busy.includes(stage) || loadingReview;
    el("retry").hidden=!["waiting_model","interrupted"].includes(stage);
    el("retry").disabled=uploading;
    el("viewer").hidden=!showReview;
    el("review").hidden=!showReview;
    el("treatment-next").hidden=showClinical;
    el("workflow-steps").hidden=!showClinical;
    el("clinical").hidden=!showClinical;
    el("clinical-form").hidden=!showClinical;
    if (!hasImages) {
      for (const img of el("phase-panels").querySelectorAll("img[src]")) img.removeAttribute("src");
      for (const link of el("phase-panels").querySelectorAll("a[href]")) link.removeAttribute("href");
    }
    if (previous?.id !== job?.id) {
      const values=job?.clinical || job?.clinical_defaults || {};
      for (const field of el("clinical-fields").querySelectorAll("input, select")) {
        field.value=values[field.name] ?? "";
        field.title=job?.source==="prepared" ? preset()?.input_sources?.[field.name] || "" : "";
      }
    }
    el("score-submit").disabled=stage==="scoring";
    el("score-submit").textContent=config?.prognosis ? "Compare 36-month RMST" : "Save baseline variables";
    for (const input of el("clinical-fields").querySelectorAll("input,select")) input.disabled=stage==="scoring";
    const blocked=["waiting_model","interrupted"].includes(stage);
    notice("job-feedback",blocked ? job?.message : "",stage==="interrupted");
    const scoreMessage=stage==="awaiting_prognosis" || (stage==="images_ready" && job.clinical) ? job.message : "";
    notice("score-feedback",scoreMessage,Boolean(scoreMessage && stage==="images_ready"));
    el("clinical-status").hidden=Boolean(config?.prognosis);
    try {
      resultView(job?.result);
    } catch(err) {
      if (job?.result) reportDiagnostic("rmst_display_failed");
      throw err;
    }
    if (showClinical && job?.result && previous?.result!==job.result) {
      reportDiagnostic("rmst_displayed");
    }
    updateWorkflow(showReview);
    if (stage==="complete" && previous?.stage==="scoring") el("result").scrollIntoView({block:"nearest"});
    const active=showClinical && ["awaiting_prognosis","complete","scoring"].includes(stage) ? "#clinical" : showReview ? "#review" : "#imaging";
    for (const link of document.querySelectorAll(".steps a")) {
      if (link.hash===active) link.setAttribute("aria-current","step"); else link.removeAttribute("aria-current");
    }
    if (openingImages) {
      updatePhaseVisibility();
      const item=job.source==="prepared" ? preset() : null;
      if (item) el("slice").value=item.preview_slice;
      scrollToSliceReview=previous?.id===job.id;
      refreshSlices();
    }
    if (busy.includes(stage)) schedule(job.id);
  }
  function clearCase() {
    el("upload-form").reset(); el("clinical-form").reset(); notice("score-feedback","");
    el("slice").value=73; el("phase").value="both"; render(null);
  }
  function leaveJob() {
    if(!job) return;
    const url=new URL(location.href);
    url.searchParams.delete("run");url.hash="";
    history.pushState(null,"",url);
    clearCase();
  }
  window.addEventListener("popstate",()=>location.reload());
  async function upload(settings) {
    const files=source==="upload" ? slots.map(slot=>[slot,el(slot).files[0]]).filter(([,f])=>f) : [];
    if (files.some(([,f])=>f.size===0 || f.size>96*1024*1024)) throw Error("Each NIfTI must be nonempty and at most 96 MiB.");
    if (files.length) fileTransfer={done:0,total:files.length};
    updateWorkflow(false);
    if (!job) {
      const draft=source==="prepared" ? "jobs?prepared_case="+encodeURIComponent(el("prepared-case").value) : "jobs";
      render(await api(draft,{method:"POST"}));
    }
    for (const [slot,file] of files) {
      const state=await api("jobs/"+job.id+"/files/"+slot,{method:"PUT",body:file});
      fileTransfer.done++;
      el(slot).value=""; render(state);
    }
    fileTransfer=null;
    updateWorkflow(false);
    render(await api("jobs/"+job.id+"/start",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify(settings)}));
  }
  for (const slot of slots) el(slot).addEventListener("change",()=>updateFileName(slot));
  el("upload-form").addEventListener("submit",async event=>{
    event.preventDefault(); if (uploading) return;
    const settings={baseline_note:el("baseline-note").value.trim(), reference_arm:el("reference-arm").value};
    uploading=true; render(job);
    let error;
    try {await upload(settings);} catch(e) {
      if (!e.inputError && fileTransfer) reportDiagnostic("upload_failed");
      error=e.message;
    }
    finally {fileTransfer=null;uploading=false;render(job);if(error) notice("job-feedback",error,true);}
  });
  el("new-case").addEventListener("click",()=>{
    const item=job?.prepared_case, note=job?.resubmit_description ?? el("baseline-note").value;
    clearCase();
    if (item) {el("prepared-case").value=item;el("baseline-note").value=note || preset()?.treatment_description || "";render(null);}
    el("imaging").scrollIntoView({block:"start"});el("baseline-note").focus();
  });
  for (const radio of document.querySelectorAll("input[name=source]")) radio.onchange=()=>{
    leaveJob();
    source=radio.value;el("reference-arm").value="";
    el("baseline-note").value=source==="prepared" ? preset()?.treatment_description || "" : "";
    render(null);
  };
  el("prepared-case").addEventListener("change",()=>{
    const selected=el("prepared-case").value;
    leaveJob();
    el("prepared-case").value=selected;
    el("baseline-note").value=preset()?.treatment_description || "";
    render(job);
  });
  el("baseline-note").addEventListener("input",()=>sourceView(!job || ["input","waiting_model","interrupted"].includes(job.stage)));
  el("retry").addEventListener("click",async()=>{
    el("upload-form").requestSubmit(el("upload-submit"));
  });
  el("phase").addEventListener("change",updatePhaseVisibility);
  function queueSlice() {
    clearTimeout(sliceTimer);
    if (remote && job && sliceCache.has(job.id+"/"+(Number(el("slice").value)-1))) {
      refreshSlices();
      return;
    }
    if (slicePointer===undefined) sliceTimer=setTimeout(refreshSlices,remote ? 230 : 0);
  }
  el("slice").addEventListener("input",queueSlice);
  el("slice").addEventListener("pointerdown",event=>{
    if (!remote) return;
    slicePointer=event.pointerId;
    clearTimeout(sliceTimer);
    pendingSlice=null;
  });
  function finishSliceDrag(event) {
    if (slicePointer!==event.pointerId) return;
    slicePointer=undefined;
    clearTimeout(sliceTimer);
    sliceTimer=setTimeout(refreshSlices,0);
  }
  window.addEventListener("pointerup",finishSliceDrag);
  window.addEventListener("pointercancel",finishSliceDrag);
  el("clinical-form").addEventListener("input",()=>{resultView(null);notice("score-feedback","");});
  el("clinical-form").addEventListener("submit",async event=>{
    event.preventDefault(); el("score-submit").disabled=true; notice("score-feedback","");
    submittingClinical=true;
    reportedDiagnostics.delete(job.id+"/rmst_displayed");
    updateWorkflow(true);
    const values=Object.fromEntries(new FormData(el("clinical-form")));
    try {
      const id=job.id;
      const next=await api("jobs/"+id+"/prognosis",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(values)});
      submittingClinical=false;
      if(job?.id===id) render(next);
    } catch(e){
      submittingClinical=false;
      updateWorkflow(true);
      notice("score-feedback",e.message,true);
      el("score-submit").disabled=false;
    }
  });
  async function init() {
    fillCases(Array.from({length:15},(_,i)=>"case"+String(i+1).padStart(2,"0")));
    sourceView(true);
    for (const p of Object.keys(phases)) {
      el("baseline-"+p).addEventListener("load",updateCaseLoading);
      el("baseline-"+p).addEventListener("error",updateCaseLoading);
    }
    if(remote) {
      fetch("assets/prepared-cases.json?v=20261211c",{credentials:"same-origin"}).then(r=>r.json()).then(items=>{
        catalog=items;
        if(!job && source==="prepared" && preset() && !el("baseline-note").value)
          el("baseline-note").value=preset().treatment_description;
      }).catch(()=>{}).finally(()=>{
        catalogLoading=false;
        sourceView(!job || ["input","waiting_model","interrupted"].includes(job.stage));
      });
    }
    try {
      config=await api("config"); connecting=false; clinicalFields(config.clinical); phasePanels();
      fillCases((config.prepared_cases || []).map(item=>item.id));
      if(source==="prepared" && preset() && !el("baseline-note").value) el("baseline-note").value=preset().treatment_description || "";
      if (!config.prepared_cases?.length) source="upload";
      const gaps=[];
      if(!config.generator) gaps.push("The GPU worker is currently unavailable. You can prepare the inputs here.");
      notice("connection",gaps.join(" "));
      const id=urlAtEntry.searchParams.get("run");
      if(id) {
        try {const saved=await api("jobs/"+encodeURIComponent(id));render(saved);return;} catch(e){if(e.status!==404) throw e;}
      }
      render(null);
    } catch(e){
      config=null;connecting=false;sourceView(true);
      notice("connection",remote ? e.message : "Online inference is currently unavailable.",true);
    }
  }
  init();
})();
