(() => {
  const manifestURL = "https://huggingface.co/buckets/YunHong123/wish-public-entry/resolve/session.json";
  const manifestCacheKey = "wish-registration-endpoints-v1";
  const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
  async function fetchRegistration(url, options={}) {
    for (let attempt=0; ; attempt++) {
      try {
        const response=await fetch(url,{cache:"no-store",referrerPolicy:"no-referrer",...options,
          signal:AbortSignal.timeout(8000)});
        if (![408,429,500,502,503,504].includes(response.status) || attempt===2) return response;
      } catch (error) {
        if (attempt===2) throw error;
      }
      await pause(500*(attempt+1));
    }
  }
  function registrationEndpoints(manifest) {
    for (const name of ["request","reply"]) {
      const u = new URL(manifest[name]);
      if (u.origin!=="https://s3.hf.co" || u.pathname!=="/YunHong123/wish-transfer-test/reviews/public-registration/"+name)
        throw Error("Session registration is unavailable.");
      const date = u.searchParams.get("X-Amz-Date")?.match(/^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z$/);
      const ttl = Number(u.searchParams.get("X-Amz-Expires"));
      const issued = date ? Date.parse(`${date[1]}-${date[2]}-${date[3]}T${date[4]}:${date[5]}:${date[6]}Z`) : NaN;
      if (!Number.isFinite(issued) || !Number.isInteger(ttl) || ttl <= 0 || issued + ttl*1000 <= Date.now()+120000)
        throw Error("Session registration links have expired. Please refresh and try again.");
    }
    return {request:manifest.request,reply:manifest.reply};
  }
  async function loadManifest() {
    let manifest;
    try {
      const response = await fetchRegistration(manifestURL+"?t="+Date.now());
      if (!response.ok) throw Error("Cannot connect to the inference service. Please refresh and try again.");
      manifest = registrationEndpoints(await response.json());
    } catch (error) {
      try { return registrationEndpoints(JSON.parse(localStorage.getItem(manifestCacheKey))); }
      catch { throw error; }
    }
    try { localStorage.setItem(manifestCacheKey,JSON.stringify(manifest)); } catch {}
    return manifest;
  }
  async function register() {
    const manifest = await loadManifest();
    const curve = {name:"ECDH",namedCurve:"P-256"};
    const keys = await crypto.subtle.generateKey(curve,false,["deriveBits"]);
    const raw = await crypto.subtle.exportKey("raw",keys.publicKey);
    const digest = new Uint8Array(await crypto.subtle.digest("SHA-256",raw));
    const id = Array.from(digest,n=>n.toString(16).padStart(2,"0")).join("");
    for(let attempt=0;attempt<24;attempt++) {
      if(attempt%3===0) {
        const put=await fetchRegistration(manifest.request,{method:"PUT",body:raw});
        if(!put.ok) throw Error("Cannot open an inference session. Please refresh and try again.");
      }
      await pause(1500+Math.random()*1300);
      const r=await fetchRegistration(manifest.reply);
      if(r.status===404) continue;
      if(!r.ok) throw Error("The inference service is unavailable.");
      const reply=await r.json(), record=reply.sessions[id];
      if(!record && reply.full) throw Error("All inference sessions are in use. Please try again later.");
      if(!record) continue;
      const bytes=Uint8Array.from(atob(record.box),c=>c.charCodeAt(0));
      const server=await crypto.subtle.importKey("raw",bytes.slice(0,65),curve,false,[]);
      const shared=await crypto.subtle.deriveBits({name:"ECDH",public:server},keys.privateKey,256);
      const material=await crypto.subtle.importKey("raw",shared,"HKDF",false,["deriveKey"]);
      const key=await crypto.subtle.deriveKey({name:"HKDF",hash:"SHA-256",salt:raw,info:new TextEncoder().encode("WISH registration")},material,{name:"AES-GCM",length:256},false,["decrypt"]);
      const clear=await crypto.subtle.decrypt({name:"AES-GCM",iv:bytes.slice(65,77),additionalData:raw},key,bytes.slice(77));
      sessionStorage.setItem("wish-session-expires",String(record.expires));
      return new TextDecoder().decode(clear);
    }
    throw Error("The workstation did not respond. Please try again.");
  }
  window.registerWishSession=register;
})();
