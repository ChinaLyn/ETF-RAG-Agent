"""只读案例回放。事件来自实际请求，间隔按演示节奏调整。不调用模型或数据库。"""
import json,time
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit
D=Path(__file__).resolve().parent
C=D/'case'
smart=(C/'sq').exists()
W=D.parent/('web' if smart else 'app/api/web')
def read(name):return (C/name).read_text(encoding='utf8')
def events(name):return [json.loads(l[6:]) for l in read(name).splitlines() if l.startswith('data: ')]
class Replay(BaseHTTPRequestHandler):
 def send(self,body,mime='application/json',status=200):
  self.send_response(status);self.send_header('Content-Type',mime+'; charset=utf-8')
  self.send_header('Cache-Control','no-store');self.end_headers()
  self.wfile.write(body.encode())
 def do_GET(self):
  p=urlsplit(self.path).path
  if p in ('/','/agent/ui'):
   page=(W/('index.html' if p=='/' else 'agent.html')).read_text(encoding='utf8')
   return self.send(page.replace('https://unpkg.com/vue@3/dist/vue.global.prod.js','/vue.js').replace('<title>','<title>案例回放 · '),'text/html')
  if smart and p=='/vue.js':return self.send(read('vue.js'),'application/javascript')
  if p.startswith('/static/') and p[8:] in ('agent.js','app.js','console.css','style.css'):
   return self.send((W/p[8:]).read_text(encoding='utf8'),'text/css' if p.endswith('css') else 'application/javascript')
  if smart:
   if p=='/api/health':return self.send(read('health'))
   if p.startswith('/api/trace/'):return self.send(read('trace'))
  else:
   if p=='/healthz':return self.send(read('rh'))
   if p=='/reports':return self.send(read('reports'))
   if p in ('/reports/1/view','/reports/1/download'):return self.send((D/'515880.html').read_text(encoding='utf8'),'text/html')
   if p=='/agent/runs':return self.send('{"items":[],"total":0}')
   if p.endswith('/events'):return self.send(': snapshot finished\n\n','text/event-stream')
  self.send_error(404)
 def do_POST(self):
  body=json.loads(self.rfile.read(min(int(self.headers.get('Content-Length',0)),16384)))
  case=None
  if smart:
   if self.path=='/api/plan' and body.get('text')==read('sq'):
    time.sleep(.7);return self.send(read('plan'))
   if self.path=='/api/search/stream' and body.get('queries')==events('search')[0]['queries'] and body.get('sources')==['web'] and body.get('rerank') and body.get('refine'):case='search'
  elif self.path=='/agent/run/stream':
   if body.get('resume_run_id'):
    if body.get('approval') is False:case='reject'
   elif body.get('question')==read('rq'):case='mixed'
   elif body.get('question')==read('wq'):case='write'
  if not case:return self.send('{"detail":"离线回放只支持说明中的问题与操作，请打开 demo/README.md。"}',status=400)
  self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
  for block in read(case).strip().split('\n\n'):
   if not block.startswith('event:'):continue
   delay=.032 if 'event: summary.delta' in block else (1.4 if 'event: step.completed' in block else .37)
   if case=='mixed' and 'event: step.finished' in block:delay=1.1
   time.sleep(delay)
   try:self.wfile.write((block+'\n\n').encode());self.wfile.flush()
   except (BrokenPipeError,ConnectionResetError):break
if __name__=='__main__':
 port=18721 if smart else 18720
 print(f'本地案例回放 http://127.0.0.1:{port}/'+('' if smart else 'agent/ui'),flush=True)
 for k in (['sq'] if smart else ['rq','wq']):print(read(k),flush=True)
 ThreadingHTTPServer(('127.0.0.1',port),Replay).serve_forever()
