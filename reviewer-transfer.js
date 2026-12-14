(() => {
  const fragment = new URLSearchParams(location.hash.slice(1));
  const store = "wish-transfer-v1";
  if(Number(sessionStorage.getItem("wish-session-expires") || Infinity)<=Date.now()/1000) {
    sessionStorage.removeItem(store);sessionStorage.removeItem("wish-session-expires");
  }
  if (fragment.has("mail") && fragment.has("key")) {
    sessionStorage.setItem(store, fragment.toString());sessionStorage.removeItem("wish-session-expires");
  }
  let invite = new URLSearchParams(sessionStorage.getItem(store) || "");
  if (!invite.has("mail") && location.hostname!=="yunhong-1.github.io") return;
  const allowed = url => {
    const u = new URL(url);
    if (u.origin !== "https://s3.hf.co" || !u.pathname.startsWith("/YunHong123/wish-transfer-test/reviews/")) throw Error("Invalid review invitation.");
    return u.href;
  };
  const utf = new TextEncoder(), decode = new TextDecoder();
  const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
  let key;
  async function connect() {
    if(key) return;
    if(!invite.has("mail")) {
      const grant=await window.registerWishSession();
      invite=new URLSearchParams(grant);
      sessionStorage.setItem(store,grant);
    }
    key=crypto.subtle.importKey("raw", Uint8Array.from(atob(invite.get("key").replace(/-/g,"+").replace(/_/g,"/")),c=>c.charCodeAt(0)), "AES-GCM", false, ["encrypt","decrypt"]);
  }
  async function seal(name, bytes) {
    const iv = crypto.getRandomValues(new Uint8Array(12));
    const ciphertext = await crypto.subtle.encrypt({name:"AES-GCM",iv,additionalData:utf.encode(name)},await key,bytes);
    return new Blob([iv,ciphertext]);
  }
  async function open(name, response) {
    const bytes = new Uint8Array(await response.arrayBuffer());
    return crypto.subtle.decrypt({name:"AES-GCM",iv:bytes.slice(0,12),additionalData:utf.encode(name)},await key,bytes.subarray(12));
  }
  async function fetchObject(url, options={}, missing=false, diagnostic=false) {
    const attempts=diagnostic ? 1 : 4;
    for(let attempt=0; attempt<attempts; attempt++) {
      try {
        const r = await fetch(allowed(url),{cache:"no-store",referrerPolicy:"no-referrer",...options,signal:AbortSignal.timeout(diagnostic ? 3000 : 150000)});
        if (missing && r.status===404) return null;
        if (r.ok) return r;
        if (r.status===403) throw new RangeError("Review invitation expired or access denied.");
        throw Error("Transfer failed (HTTP "+r.status+").");
      } catch (e) {
        if (e instanceof RangeError || attempt===attempts-1) throw e;
        await pause(900*(attempt+1));
      }
    }
  }
  let links, tail=Promise.resolve();
  async function directions() {
    if (!links) links=JSON.parse(decode.decode(await open("bootstrap",await fetchObject(invite.get("mail")))));
    return links;
  }
  async function hash(bytes) {
    return Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",bytes)),v=>v.toString(16).padStart(2,"0")).join("");
  }
  async function perform(message,file) {
    const urls=await directions();
    if(file) {
      const bytes=await file.arrayBuffer();
      message.sha256=await hash(bytes);
      const target=urls.input || await perform({op:"upload_link",job:message.job,slot:message.slot,size:bytes.byteLength});
      await fetchObject(target,{method:"PUT",body:await seal("input",bytes)});
    }
    message.rid=crypto.randomUUID();
    let payload=utf.encode(JSON.stringify(message));
    if(urls.requestBytes) {
      if(payload.length>urls.requestBytes) throw Error("Request exceeds the size limit.");
      const padded=new Uint8Array(urls.requestBytes).fill(32);
      padded.set(payload);payload=padded;
    }
    const diagnostic=message.op==="diagnostic";
    await fetchObject(urls.request,{method:"PUT",body:await seal("request",payload)},false,diagnostic);
    const deadline=Date.now()+(diagnostic ? 2200 : 300000);
    while(Date.now()<deadline) {
      await pause(1200);
      const r=await fetchObject(urls.reply,{},true,diagnostic);
      if (!r) continue;
      const reply=JSON.parse(decode.decode(await open("reply",r)));
      if (reply.rid!==message.rid) continue;
      if (reply.error) throw Object.assign(Error(reply.error),{inputError:reply.input_error===true});
      if(message.op==="download") {
        const bytes=await open("volume",await fetchObject(urls.volume));
        if(await hash(bytes)!==reply.value.sha256) throw Error("Volume verification failed.");
        return new Blob([bytes],{type:"application/gzip"});
      }
      return reply.value;
    }
    if (diagnostic) return;
    throw Error("The workstation did not respond. Check the connection and retry.");
  }
  function command(message,file) {
    const run=tail.then(connect).then(()=>navigator.locks
      ? navigator.locks.request("wish-review-"+invite.get("key").slice(0,16),()=>perform(message,file))
      : perform(message,file));
    tail=run.catch(()=>{});
    return run;
  }
  function diagnostic(event,job) {
    // Diagnostic requests must wait for the active operation's reply.
    const run=tail.then(()=>{
      if (!links) return;
      const send=()=>perform({op:"diagnostic",event,job});
      return navigator.locks ? navigator.locks.request("wish-review-"+invite.get("key").slice(0,16),{ifAvailable:true},lock=>lock && send()) : send();
    });
    tail=run.catch(()=>{});
  }
  async function api(path,options={}) {
    if(path==="config") return command({op:"config"});
    const [route,query]=path.split("?");
    const [,job,op,slot]=route.split("/");
    if(!job) return command({op:"new",case:new URLSearchParams(query).get("prepared_case")});
    if(!op) return command({op:"state",job});
    if(op==="files") return command({op:"upload",job,slot},options.body);
    return command({op,job,values:JSON.parse(options.body)});
  }
  async function readSlicePack({name,url},signal) {
    const response=await fetch(allowed(url),{
      cache:"no-store",referrerPolicy:"no-referrer",signal:AbortSignal.any([signal,AbortSignal.timeout(30000)])
    });
    if(response.status===404) return null;
    if(!response.ok) throw Error("Slice prefetch is unavailable.");
    const payload=await open(name,response);
    const stream=new Blob([payload]).stream().pipeThrough(new DecompressionStream("gzip"));
    return new Response(stream).json();
  }
  window.wishReview={command,api,readSlicePack,diagnostic};
})();
