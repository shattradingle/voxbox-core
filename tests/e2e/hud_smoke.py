"""Standalone muted browser check. Run with Playwright and Chromium available."""

import os
from pathlib import Path
from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    b = pw.chromium.launch(
        executable_path=os.environ.get("CHROMIUM_BIN"), headless=True, args=["--mute-audio"]
    )
    p = b.new_page()
    errors = []
    p.on("pageerror", lambda e: errors.append(e.name))

    def asset(r):
        name = r.request.url.split("/")[-1] or "index.html"
        path = Path(__file__).resolve().parents[2] / "clients/web" / name
        if path.is_file():
            r.fulfill(path=path)
        else:
            r.abort()

    p.route("**/*", asset)
    p.add_init_script("""window.sent=[];window.WebSocket=class extends EventTarget {
        static OPEN=1;constructor(){super();this.readyState=1;window.ws=this;setTimeout(()=>this.dispatchEvent(new Event('open')),5)}
        send(s){sent.push(JSON.parse(s))} close(){}
    };window.receive=data=>ws.dispatchEvent(new MessageEvent('message',{data:data instanceof ArrayBuffer?data:JSON.stringify(data)}));
    navigator.geolocation.getCurrentPosition=cb=>cb({coords:{latitude:51.5,longitude:-0.12,accuracy:20},timestamp:Date.now()});""")
    p.goto("https://hud.test/")
    p.wait_for_function("sent.length>0", timeout=3000)
    p.evaluate("receive({type:'hello'})")
    assert p.locator("#sound-btn").count() == 1
    p.evaluate("receive({type:'location_request'})")
    assert not p.evaluate("sent.some(x=>x.type==='loc')")
    p.click("#location-btn")
    p.evaluate("receive({type:'location_request'})")
    assert p.evaluate("sent.some(x=>x.type==='loc')")
    p.click("#sound-btn")
    p.evaluate(
        """()=>{receive({type:'state',state:'speaking'});const a=new Uint8Array(44104);a.set([86,80,2,2]);receive(a.buffer);receive({type:'playback_done',turn_id:'test'})}"""
    )
    assert not p.evaluate("sent.some(x=>x.type==='playback_done')")
    p.wait_for_function("sent.some(x=>x.type==='playback_done'&&x.turn_id==='test')", timeout=2500)
    p.evaluate(
        """()=>{for(let i=0;i<2;i++)receive({type:'job_result',event_id:'job:1',text:'finished review'})}"""
    )
    assert p.get_by_text("finished review", exact=False).count() == 1
    assert p.evaluate("sent.filter(x=>x.type==='result_ack').length") == 2
    p.evaluate(
        """()=>{window.stopped=false;navigator.mediaDevices.getUserMedia=()=>new Promise(resolve=>{window.allow=()=>resolve({getTracks:()=>[{stop:()=>{window.stopped=true}}]})});receive({type:"state",state:"listening"})}"""
    )
    p.click("#voice-orb")
    p.evaluate("""()=>{ws.dispatchEvent(new Event("close"));allow()}""")
    assert p.evaluate("stopped"), "Late microphone permission retained a stream after disconnect"
    assert not errors, errors
    print(
        "HUD passed: opt-in location, muted 22.05 kHz Web Audio drain, result replay, ack and late microphone grant"
    )
    b.close()
