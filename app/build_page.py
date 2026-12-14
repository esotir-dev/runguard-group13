import json
t=open('runguard_v3.html').read()
d=json.dumps(json.load(open('rg_data.json')),separators=(',',':')).replace('<','\\u003c')
m=json.dumps(json.load(open('demo_log.json')),separators=(',',':')).replace('<','\\u003c')
fbj=json.dumps(json.load(open('/home/claude/g13/fb/fb.json')),separators=(',',':')).replace('<','\\u003c')
sj=json.dumps(json.load(open('/home/claude/g13/fb/sched_app.json')),separators=(',',':')).replace('<','\\u003c')
t=t.replace('__RG_DATA__',d).replace('__RG_DEMO__',m).replace('__RG_FB__',fbj).replace('__RG_SCHED__',sj)
open('index.html','w').write(t); print(len(t)//1024,'KB')
