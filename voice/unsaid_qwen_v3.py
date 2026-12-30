"""Local multilingual voice demo. Python 3.11, ffmpeg, pip install qwen-tts soundfile sentencepiece."""
import re, functools, io, json, os, subprocess, tempfile, wave, time, inspect
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse
PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>Unsaid · Voice studio v3</title>
<style>body{max-width:530px;margin:6vh auto;padding:24px;color:#192f54;background:#faf5ec;font:18px/1.5 system-ui}h1{font:64px Georgia;margin:0}b{color:#ae3624}input,textarea,button,audio,select{display:block;width:100%;margin:12px 0;box-sizing:border-box;font:inherit}button,textarea{border-radius:14px;padding:14px;border:1px solid #cbcacc}button{background:#193154;color:white;cursor:pointer}button:disabled{opacity:.5}#speak{background:#b93923}small{display:block;color:#54637b}a{color:inherit}</style>
<h1>Unsaid</h1><b>Personal voice · Qwen3-TTS</b>
<p>Choose a clear 10–15 second clip of your own voice.</p>
<input id=f type=file accept="audio/*"><audio id=ref controls></audio>
<button id=enroll>Use my recording</button>
<small>Only your first 20 seconds are used. Stop the local server to clear your profile.</small>
<textarea id=t rows=3 maxlength=280>It's good to see you again. Can we take a walk together?</textarea>
<label>Speech language <select id=language><option value=English>English</option><option value=Chinese>中文 Mandarin</option><option value=Russian>Русский</option></select></label>
<button id=translate>Translate English to Chinese</button>
<small>For Mandarin, translate English first or enter Chinese directly. Review before generating.</small>
<button id=speak disabled>Generate speech</button>
<small id=timing></small><p id=msg role=status></p><audio id=out controls></audio><a id=link hidden download="unsaid.wav">Download WAV</a>
<script>
const $=id=>document.getElementById(id)
function audio(id,file){let a=$(id);if(a.src)URL.revokeObjectURL(a.src);a.src=URL.createObjectURL(file)}
let ready=false
function clearClip(){
 const a=$('out'); a.pause();if(a.src)URL.revokeObjectURL(a.src)
 a.removeAttribute('src');a.load();$('link').hidden=true
}
function reset(){clearClip();$('timing').textContent=$('msg').textContent=''}
$('t').oninput=$('language').onchange=reset
$('f').onchange=()=>{reset();ready=false;$('speak').disabled=true;if($('f').files.length)audio('ref',$('f').files[0])}
async function run(action){
 clearClip()
 const file=$('f').files[0],text=$('t').value.trim(),language=$('language').value
 const enroll=action==='create',trans=action==='translate',zh=/[一-鿿]/.test(text)
 const msg=$('msg'),timing=$('timing')
 if(enroll?!file:!text)return msg.textContent=enroll?'Choose a recording.':'Enter text.'
 if(trans&&zh)return msg.textContent='Chinese text detected. Select Mandarin and generate speech.'
 if(action==='synthesize'&&language==='Chinese'&&!zh)return run('translate')
 if(enroll){ready=false;timing.textContent=''}
 const lock=v=>{for(const id of ['translate','enroll','f','t','language','speak'])$(id).disabled=v}
 lock(true)
 const start=Date.now(),label=enroll?'Preparing voice':trans?'Translating (first run downloads model)':'Generating speech'
 const tick=()=>msg.textContent=label+' … '+Math.floor((Date.now()-start)/1000)+' s'
 tick();const timer=setInterval(tick,500)
 try{
 const r=await fetch(trans?'/translate':'/voice/'+action,{method:'POST',headers:{'Content-Type':enroll?'application/octet-stream':'application/json'},body:enroll?file:JSON.stringify({text,language})})
 if(!r.ok)throw Error(await r.text())
 const seconds=r.headers.get('X-Seconds')+' s'
 if(enroll){ready=true;msg.textContent='Voice ready.'}
 else if(trans){
 $('t').value=(await r.json()).translation;$('language').value='Chinese'
 timing.textContent='Translation: '+seconds
 msg.textContent='Review the Chinese text, then press Generate speech.'
 }else{
 audio('out',await r.blob());$('link').href=$('out').src;$('link').hidden=false
 msg.textContent='Speech: '+seconds+'. Press play.'
 }
 }catch(e){msg.textContent=e.message}
 finally{clearInterval(timer);lock(false);$('speak').disabled=!ready}
}
$('enroll').onclick=()=>run('create')
$('translate').onclick=()=>run('translate')
$('speak').onclick=()=>run('synthesize')
</script>"""
def prepare(raw,path):
    with tempfile.TemporaryDirectory() as folder:
        source=Path(folder)/'input.audio'
        source.write_bytes(raw)
        subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-protocol_whitelist','file,pipe','-i',str(source),'-vn','-t','20','-ar','24000','-ac','1','-c:a','pcm_s16le',str(path)],check=True,timeout=30)
    with wave.open(str(path)) as w:
        if w.getnframes()<6*w.getframerate(): raise ValueError('Please use at least 6 seconds of speech.')
class Handler(BaseHTTPRequestHandler):
    def reply(self,data,kind='text/plain',code=200):
        if isinstance(data,str): data=data.encode()
        self.send_response(code)
        self.send_header('Content-Type',kind)
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(data)))
        self.send_header('X-Seconds','%.2f'%(time.monotonic()-self.start))
        self.end_headers();self.wfile.write(data)
    def do_GET(self):
        self.start=time.monotonic()
        self.reply(PAGE,'text/html; charset=utf-8') if urlparse(self.path).path=='/' else self.reply('Missing',code=404)
    def do_POST(self):
        self.start=time.monotonic()
        if self.headers.get('Origin',origin)!=origin or self.headers.get('Host')!=urlparse(origin).netloc:
            return self.reply('Local requests only',code=403)
        try:
            n=int(self.headers.get('Content-Length',0))
            if not 0<n<=15000000: raise ValueError('Use a file below 15 MB.')
            raw=self.rfile.read(n)
            if self.path=='/voice/create':
                with tempfile.TemporaryDirectory() as folder:
                    path=Path(folder)/'sample.wav'
                    prepare(raw,path)
                    self.server.profile=model.create_voice_clone_prompt(ref_audio=str(path),x_vector_only_mode=True)
                self.server.clips={}
                self.server.ready=True
                return self.reply('Ready')
            if self.path=='/translate':
                text=json.loads(raw)['text'].strip()
                if not 0<len(text)<=280:raise ValueError('Enter 1 to 280 characters.')
                return self.reply(json.dumps({'translation':translate(text)},ensure_ascii=False),'application/json')
            if self.path!='/voice/synthesize':return self.reply('Missing',code=404)
            if not getattr(self.server,'ready',False):raise ValueError('Upload your sample first.')
            text=json.loads(raw)['text'].strip()
            if not 0<len(text)<=280:raise ValueError('Enter 1 to 280 characters.')
            language=json.loads(raw).get('language','English')
            if language not in {'English','Chinese','Russian'}:raise ValueError('Choose a supported language.')
            if language=='Chinese' and not re.search('[一-鿿]',text):
                raise ValueError('Translate to Chinese first.')
            key=(language,text)
            if key in self.server.clips:return self.reply(self.server.clips[key],'audio/wav')
            wavs,sr=model.generate_voice_clone(text=text,language=language,voice_clone_prompt=self.server.profile)
            buf=io.BytesIO()
            sf.write(buf,wavs[0],sr,format='WAV')
            if len(self.server.clips)>=12:self.server.clips.pop(next(iter(self.server.clips)))
            self.server.clips[key]=buf.getvalue()
            self.reply(buf.getvalue(),'audio/wav')
        except Exception as e:
            print(type(e).__name__,str(e))
            if self.path=='/translate':
                return self.reply('Translation failed ('+type(e).__name__+'): '+str(e)[:320]+' | Paste Chinese directly to bypass translation.',code=400)
            self.reply(str(e) if isinstance(e,ValueError) else 'Check the terminal for details. Try a WAV recording.',code=400)
origin='http://127.0.0.1:8000'
translation_model=None
translation_tokenizer=None
@functools.lru_cache(maxsize=64)
def translate(text):
    global translation_model,translation_tokenizer
    from transformers import MarianMTModel, MarianTokenizer
    import torch
    if translation_model is None:
        name='Helsinki-NLP/opus-mt-en-zh'
        translation_tokenizer=MarianTokenizer.from_pretrained(name)
        translation_model=MarianMTModel.from_pretrained(
            name, revision='68e1208cb5c05563fa24b83785b660c65ba7b047',
            use_safetensors=True
        ).eval()
    with torch.inference_mode():
        ids=translation_model.generate(**translation_tokenizer(text,return_tensors='pt'),max_new_tokens=256,num_beams=1,do_sample=False)
    result=translation_tokenizer.decode(ids[0],skip_special_tokens=True).strip()
    if not re.search('[一-鿿]',result): raise ValueError('No Chinese translation returned. Try a shorter sentence or paste Chinese.')
    return result
if __name__=='__main__':
    import sys
    if '--test-translation' in sys.argv:
        print(translate('I need some water.'))
        sys.exit(0)
    import torch, soundfile as sf
    from qwen_tts import Qwen3TTSModel
    device='cuda:0' if torch.cuda.is_available() else 'cpu'
    dtype=torch.bfloat16 if device.startswith('cuda') and torch.cuda.is_bf16_supported() else (torch.float16 if device.startswith('cuda') else torch.float32)
    print('Loading Qwen3-TTS Base on',device,flush=True)
    model=Qwen3TTSModel.from_pretrained(
        'Qwen/Qwen3-TTS-12Hz-0.6B-Base',
        device_map=device,
        dtype=dtype,
        attn_implementation='sdpa')
    print(origin,flush=True)
    HTTPServer(('127.0.0.1',8000),Handler).serve_forever()
