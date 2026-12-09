(() => {
  const fragment = new URLSearchParams(location.hash.slice(1));
  const store = "wish-transfer-v1";
  if (fragment.has("mail") && fragment.has("key")) sessionStorage.setItem(store, fragment.toString());
  const invite = new URLSearchParams(sessionStorage.getItem(store) || "");
  if (!invite.has("mail")) {
    if (location.hostname==="yunhong-1.github.io" || location.hostname.endsWith(".hf.space")) {
      const form=document.getElementById("review-access");
      form.hidden=false;
      form.onsubmit=event=>{
        event.preventDefault();
        const field=document.getElementById("review-invitation");
        try {
          const token=new URLSearchParams(new URL(field.value.trim()).hash.slice(1));
          if(!token.has("mail") || !token.has("key")) throw Error();
          sessionStorage.setItem(store,token.toString());
          location.reload();
        } catch {
          field.setCustomValidity("Paste the full reviewer invitation link.");field.reportValidity();
          field.oninput=()=>field.setCustomValidity("");
        }
      };
    }
    return;
  }
  const allowed = url => {
    const u = new URL(url);
    if (u.origin !== "https://s3.hf.co" || !u.pathname.startsWith("/YunHong123/wish-transfer-test/reviews/")) throw Error("Invalid review invitation.");
    return u.href;
  };
  const utf = new TextEncoder(), decode = new TextDecoder();
  const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
  const key = crypto.subtle.importKey("raw", Uint8Array.from(atob(invite.get("key").replace(/-/g,"+").replace(/_/g,"/")),c=>c.charCodeAt(0)), "AES-GCM", false, ["encrypt","decrypt"]);
  async function seal(name, bytes) {
    const iv = crypto.getRandomValues(new Uint8Array(12));
    const ciphertext = await crypto.subtle.encrypt({name:"AES-GCM",iv,additionalData:utf.encode(name)},await key,bytes);
    return new Blob([iv,ciphertext]);
  }
  async function open(name, response) {
    const bytes = new Uint8Array(await response.arrayBuffer());
    return crypto.subtle.decrypt({name:"AES-GCM",iv:bytes.slice(0,12),additionalData:utf.encode(name)},await key,bytes.subarray(12));
  }
  async function fetchObject(url, options={}, missing=false) {
    for(let attempt=0; attempt<4; attempt++) {
      try {
        const r = await fetch(allowed(url),{cache:"no-store",referrerPolicy:"no-referrer",...options,signal:AbortSignal.timeout(150000)});
        if (missing && r.status===404) return null;
        if (r.ok) return r;
        if (r.status===403) throw new RangeError("Review invitation expired or access denied.");
        throw Error("Transfer failed (HTTP "+r.status+").");
      } catch (e) {
        if (e instanceof RangeError || attempt===3) throw e;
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
      await fetchObject(urls.input,{method:"PUT",body:await seal("input",bytes)});
    }
    message.rid=crypto.randomUUID();
    await fetchObject(urls.request,{method:"PUT",body:await seal("request",utf.encode(JSON.stringify(message)))});
    const deadline=Date.now()+300000;
    while(Date.now()<deadline) {
      await pause(1200);
      const r=await fetchObject(urls.reply,{},true);
      if (!r) continue;
      const reply=JSON.parse(decode.decode(await open("reply",r)));
      if (reply.rid!==message.rid) continue;
      if (reply.error) throw Error(reply.error);
      if(message.op==="download") {
        const bytes=await open("volume",await fetchObject(urls.volume));
        if(await hash(bytes)!==reply.value.sha256) throw Error("Volume verification failed.");
        return new Blob([bytes],{type:"application/gzip"});
      }
      return reply.value;
    }
    throw Error("The workstation did not respond. Check the connection and retry.");
  }
  function command(message,file) {
    const run=tail.then(()=>navigator.locks
      ? navigator.locks.request("wish-review-"+invite.get("key").slice(0,16),()=>perform(message,file))
      : perform(message,file));
    tail=run.catch(()=>{});
    return run;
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
  window.wishReview={command,api};
})();
