"use strict";
// Focused UI acceptance with metadata fixtures. No inference binary, Hub access,
// model download, quantization, or filesystem cleanup operation is executed.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const http = require("node:http");
const { chromium } = require(process.env.CLUMSY_PLAYWRIGHT || "playwright");
const workspace = path.resolve(__dirname, "../.."), source = path.join(workspace, "clumsy-inference/src/server");
const evidence = fs.mkdtempSync(path.join(workspace, "target/library-ui-"));
const files = new Map([[/^\/$/, "dashboard.html"], [/^\/dashboard.css$/, "dashboard.css"], [/^\/manager.css$/, "manager.css"],
  [/^\/dashboard.js$/, "dashboard.js"], [/^\/manager.js$/, "manager.js"], [/^\/source-picker.js$/, "source-picker.js"],
  [/^\/schema-form.js$/, "schema-form.js"], [/^\/vendor\/alpine-csp-3.17.5.min.js$/, "vendor/alpine-csp-3.17.5.min.js"]]);
const format = (id, tiers) => ({id, label:id.toUpperCase(), available:true, default_tiers:tiers});
const encoding = {enabled:true,container:"safetensors",memory_note:"Loads the complete source in CPU RAM, plus encoding scratch.",formats:[
  format("q8_0",null),format("iq4_xs",["iq4_xs","q5_k","q6_k"]),format("q4_k",["q4_k","q5_k","q6_k"]),
  format("q5_k",["q5_k","q6_k","q8_0"]),format("q6_k",["q6_k","q8_0","q8_0"])
],presets:[{id:"uniform",label:"Uniform",description:"One encoding for eligible projections."},
  {id:"balanced",label:"Balanced",description:"Increase encoding precision across early, middle and late depth thirds."}]};
const posts = [], errors = [], remote = [], unknown = [];
let library = [{id:"base",source:"owner/base",kind:"model",asset_type:"assets",availability:"downloaded",description:"Dense BF16 checkpoint",local_path:"/fixture/cache/base",storage:"shared_hf_cache",can_delete_files:true}], jobs = [], retained = [];
let holdExport, releaseExport;
const status = () => ({state:"idle",ready:false,model:null,instance_id:null,device:null,lanes:0,max_seq_len:null,
  runtime:{active_lanes:0,queued_requests:0,recent:[]},load:{stage:"idle",assets:[],weights:[],completed_groups:0,total_groups:0},
  sessions:[],downloads:{jobs:[]},exports:{jobs},scheduler:{active:false,waiting:0},
  image_generation:{enabled:false,busy:false},audio_speech:{enabled:false,busy:false}});
const json = (response, value, code=200) => {response.writeHead(code,{"Content-Type":"application/json"});response.end(JSON.stringify(value));};
const server = http.createServer(async (request, response) => {
  try {
    const url = new URL(request.url, "http://localhost");
    for (const [pattern, file] of files) if (pattern.test(url.pathname)) {
      response.writeHead(200,{"Content-Type":file.endsWith(".html")?"text/html":file.endsWith(".css")?"text/css":"text/javascript",
        "Content-Security-Policy":"default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; media-src 'self' blob:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"});
      response.end(fs.readFileSync(path.join(source,file)));return;
    }
    let text="";for await(const chunk of request) text+=chunk;
    const body=text?JSON.parse(text):null;
    if(request.method==="POST") posts.push({path:url.pathname,body});
    if(url.pathname==="/api/status") return json(response,status());
    if(url.pathname==="/api/discovery") return json(response,{families:[],devices:[],quantization_formats:[]});
    if(url.pathname==="/api/models/catalog") return json(response,{profiles:[],image_profiles:[],presets:[]});
    if(url.pathname==="/api/speech/profiles") return json(response,{profiles:[]});
    if(url.pathname==="/api/speech/voices") return json(response,{voices:[]});
    if(url.pathname==="/api/configuration/schema") return json(response,{text:{type:"object"},image:{type:"object"},speech:{type:"object"}});
    if(["/api/images/resolve","/api/speech/resolve"].includes(url.pathname)) return json(response,{requested:{},form_values:{profile:body.profile,overrides:{}}});
    if(url.pathname==="/api/sources/complete") return json(response,{items:[]});
    if(url.pathname==="/api/sources/normalize") return json(response,body.source.includes("/blob/")
      ?{source:"https://hf.co/models/owner/repo",revision:"release",subfolder:"",file:"model-q4.gguf"}
      :{source:"owner/assets",revision:"main",subfolder:null,file:null});
    if(url.pathname==="/api/library/inspect") return json(response,{source:"owner/assets",revision:"pinned-assets",subfolder:"",requested_revision:"main",
      files:[{path:"vl.safetensors",bytes:100,kind:"weights",group:"",cached:false},{path:"vae.safetensors",bytes:50,kind:"weights",group:"",cached:true}],
      groups:[],selected_files:[],entrypoint:null,requires_selection:true,reason:"Choose the component files.",truncated:false});
    if(url.pathname==="/api/library"&&request.method==="GET") return json(response,{items:library,retained});
    if(url.pathname==="/api/library"&&request.method==="POST") {
      const entry={id:body.alias,source:body.source,kind:body.kind||"file",asset_type:body.kind==="directory"?"assets":"asset",availability:"downloaded",files:body.files||[body.file],local_path:"/fixture/"+body.alias};
      library.push(entry);return json(response,{entry,job:null});
    }
    if(url.pathname==="/api/library/encoding") return json(response,encoding);
    if(url.pathname==="/api/library/exports"&&request.method==="POST") {
      if(holdExport) await holdExport;
      const job={id:"export-1",source:body.source,alias:body.alias,encoding:body.encoding,state:"running",progress:{stage:"writing",total_tensors:2,completed_tensors:1,completed_bytes:10,payload_bytes:40,quantized_tensors:2}};
      jobs=[job];return json(response,{job},202);
    }
    if(url.pathname==="/api/library/exports/export-1") return json(response,{...jobs[0],progress:{...jobs[0].progress,plan:{quantized_tensors:2,payload_bytes:40,tensors:[
      {name:"model.layers.0.q_proj.weight",role:"attention_query",layer:0,target_encoding:"ggml.iq4_xs.v1",reason:"Early tier"},
      {name:"model.layers.39.down_proj.weight",role:"ffn_down",layer:39,target_encoding:"ggml.q8_0.v1",reason:"Final tier"}
    ]}}});
    if(url.pathname==="/api/library/exports/export-1/cancel") {jobs[0]={...jobs[0],state:"cancelling"};return json(response,{job:jobs[0]});}
    if(url.pathname==="/api/library/removal-plan") return json(response,{can_delete_files:true,removal_reason:"Only unreferenced cache files are removed.",reclaimable_bytes:1024,shared_files:1,
      files:[{path:"model.safetensors",bytes:1024,action:"remove",reason:"No other alias references this weight."},{path:"config.json",bytes:64,action:"keep",reason:"Shared with another alias."}]});
    if(url.pathname==="/api/library/remove") {library=library.filter(item=>item.id!==body.alias);return json(response,{success:true,files_removed:body.remove_files});}
    if(url.pathname==="/api/library/restore") {const item=retained.find(item=>item.key===body.key);library.push({id:body.alias,source:item.source,local_path:item.local_path,availability:"local",kind:"file",asset_type:"asset"});retained=[];return json(response,{success:true});}
    if(url.pathname==="/favicon.ico") {response.writeHead(204);response.end();return;}
    unknown.push(request.method+" "+request.url);json(response,{error:{message:"Unexpected fixture request"}},404);
  } catch(error) {errors.push(String(error));if(!response.headersSent) json(response,{error:{message:String(error)}},500);else response.end();}
});

async function main() {
  await new Promise(resolve=>server.listen(0,"127.0.0.1",resolve));
  const base=`http://127.0.0.1:${server.address().port}`, browser=await chromium.launch({headless:true});
  const page=await browser.newPage({viewport:{width:1440,height:1000}});page.setDefaultTimeout(10000);
  page.on("pageerror",error=>errors.push(error.message));
  page.on("console",message=>{if(/Alpine|Content Security Policy|Refused to|invalid form control.*not focusable/i.test(message.text())) errors.push(message.text());});
  page.on("request",request=>{if(!request.url().startsWith(base)) remote.push(request.url());});
  try {
    await page.goto(base);await page.waitForFunction(()=>window.Alpine&&Alpine.$data(document.body).connected);
    const panel=page.locator("#library-panel"), add=page.locator("#add-model-dialog");
    await panel.getByRole("button",{name:"Add model",exact:true}).click();
    await page.locator("#model-source").fill("https://huggingface.co/owner/repo/blob/release/model-q4.gguf?download=true");
    await page.locator("#model-alias").fill("url-model");await page.locator("#add-model-submit").click();await add.waitFor({state:"hidden"});
    assert.deepEqual(posts.find(post=>post.path==="/api/sources/normalize").body,{source:"https://huggingface.co/owner/repo/blob/release/model-q4.gguf?download=true"});
    assert.deepEqual(posts.find(post=>post.path==="/api/library").body,{alias:"url-model",source:"https://hf.co/models/owner/repo",revision:"release",subfolder:"",file:"model-q4.gguf",download:true});
    assert(!posts.some(post=>post.path==="/api/library/inspect"));

    await panel.getByRole("button",{name:"Add model",exact:true}).click();await page.locator("#model-source").fill("owner/assets");await page.locator("#model-alias").fill("image-assets");
    await page.locator("#source-binding").selectOption("directory");await page.locator("#add-model-submit").click();await page.locator("#file-review-title").waitFor({state:"visible"});
    await add.getByRole("checkbox",{name:/vl.safetensors/}).check();await add.getByRole("checkbox",{name:/vae.safetensors/}).check();assert.equal(await page.locator("#source-entrypoint").isVisible(),false);
    await page.locator("#add-model-submit").click();await add.waitFor({state:"hidden"});
    const collection=posts.filter(post=>post.path==="/api/library")[1].body;assert.equal(collection.kind,"directory");assert.equal(collection.entrypoint,"");assert.equal(collection.revision,"pinned-assets");

    const baseCard=panel.locator(".library-card").filter({has:page.getByRole("heading",{name:"base",exact:true})});
    await baseCard.getByRole("button",{name:"Quantize…",exact:true}).click();const dialog=page.locator("#library-export-dialog");
    await page.locator("#export-format").selectOption("iq4_xs");await page.locator("#export-policy").selectOption("balanced");
    await page.locator("#export-all-layers").uncheck();await page.locator("#export-layers").fill("0-2, 39");
    await dialog.locator(".encoding-advanced summary").click();await page.locator("#export-custom-tiers").check();await page.locator("#export-middle").selectOption("q6_k");await page.locator("#export-late").selectOption("q8_0");
    assert.match(await dialog.locator(".encoding-summary").innerText(),/Early third: IQ4_XS · Middle third: Q6_K · Final third: Q8_0/);
    await page.screenshot({path:path.join(evidence,"encoding-desktop.png")});
    holdExport=new Promise(resolve=>{releaseExport=resolve;});await page.locator("#start-library-export").click();
    await page.waitForFunction(()=>Alpine.$data(document.body).pending==="export");await page.keyboard.press("Escape");assert.equal(await dialog.evaluate(element=>element.open),true);
    assert.equal(await page.locator("#export-format").isDisabled(),true);releaseExport();holdExport=null;await dialog.waitFor({state:"hidden"});
    assert.deepEqual(posts.find(post=>post.path==="/api/library/exports").body.encoding,{format:"iq4_xs",preset:"balanced",layers:[0,1,2,39],tier_formats:["iq4_xs","q6_k","q8_0"]});
    await panel.getByRole("button",{name:"Tensor plan and details"}).click();const detail=page.locator("#library-export-details");
    await detail.getByText("model.layers.39.down_proj.weight",{exact:true}).waitFor();await page.locator("#export-plan-search").fill("39");assert.equal(await detail.locator("tbody tr").count(),1);
    await detail.getByRole("button",{name:"Cancel job",exact:true}).click();await page.waitForFunction(()=>Alpine.$data(document.body).exportDetail.state==="cancelling");assert.match(await detail.locator("[role=status]").innerText(),/safe boundary/);
    await detail.getByRole("button",{name:"Close",exact:true}).click();jobs[0]={...jobs[0],state:"cancelled"};

    await baseCard.getByRole("button",{name:"Remove…",exact:true}).click();const remove=page.locator("#library-remove-dialog");
    await page.locator("#remove-library-files").waitFor();await page.waitForFunction(()=>Alpine.$data(document.body).canRemoveFiles);
    assert.equal(await page.locator("#remove-library-files").isChecked(),false);await remove.locator(".removal-plan summary").click();assert.match(await remove.innerText(),/Shared with another alias/);
    await page.locator("#remove-library-files").check();await page.locator("#confirm-library-remove").click();await remove.waitFor({state:"hidden"});assert.deepEqual(posts.find(post=>post.path==="/api/library/remove").body,{alias:"base",remove_files:true});

    retained=[{key:"kept-copy",alias:"retained-copy",source:"/fixture/retained.safetensors",local_path:"/fixture/retained.safetensors"}];
    await panel.getByRole("button",{name:"Refresh",exact:true}).click();await panel.getByRole("button",{name:"Restore alias…",exact:true}).click();
    await page.locator("#restore-library-alias").fill("restored-copy");await page.locator("#library-restore-dialog").getByRole("button",{name:"Restore alias",exact:true}).click();
    await page.locator("#library-restore-dialog").waitFor({state:"hidden"});assert.deepEqual(posts.find(post=>post.path==="/api/library/restore").body,{key:"kept-copy",alias:"restored-copy"});

    await page.setViewportSize({width:390,height:844});const restored=panel.locator(".library-card").filter({has:page.getByRole("heading",{name:"restored-copy",exact:true})});
    await page.waitForFunction(()=>!Alpine.$data(document.body).exportBusy);await restored.getByRole("button",{name:"Quantize…",exact:true}).click();
    await dialog.waitFor({state:"visible"});
    assert(await dialog.evaluate(element=>{const width=element.getBoundingClientRect().width;return width>0&&width<=innerWidth;}));
    assert(await page.locator("#library-export-title").evaluate(element=>{const bounds=element.getBoundingClientRect();return bounds.top>=0&&bounds.bottom<innerHeight;}),"reopening the dialog keeps its title in view");
    await page.screenshot({path:path.join(evidence,"encoding-mobile.png")});
    const suggestionsVisible=await page.locator("#export-source").getAttribute("aria-expanded")==="true";
    await page.keyboard.press("Escape");
    if(suggestionsVisible) {assert.equal(await dialog.evaluate(element=>element.open),true,"the visible suggestion popup owns the first Escape");await page.keyboard.press("Escape");}
    await dialog.waitFor({state:"hidden"});
    await page.locator("#images-tab").click();await page.locator(".image-component-guide summary").click();assert.match(await page.locator(".image-component-guide").innerText(),/diffusion_models\//);
    assert.deepEqual(remote,[]);assert.deepEqual(unknown,[]);assert.deepEqual(errors,[]);
    console.log(JSON.stringify({result:"passed",browser:browser.version(),evidence,checks:["strict CSP render","URL revision normalization","asset collection","progressive IQ4_XS policy","custom tiers","layer range submission","pending export dialog","tensor plan","cancel boundary","shared-cache removal plan","retained restore","mobile layout"]},null,2));
  } finally {releaseExport?.();await browser.close();server.closeAllConnections();await new Promise(resolve=>server.close(resolve));}
}
main().catch(error=>{console.error(error);server.closeAllConnections();server.close();process.exitCode=1;});
