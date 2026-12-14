import json,sys,time,subprocess,urllib.request,pathlib
U="http://127.0.0.1:8001/api/"
def call(path,body=None):
    r=urllib.request.Request(U+path,None if body is None else json.dumps(body).encode(),{"Content-Type":"application/json"})
    return json.load(urllib.request.urlopen(r,timeout=120))
def check(name,ok,got=""):print("PASS" if ok else "FAIL",name,got)
P=[18.5869,.6022,4.8883,.6016,79.0662,.1884,42.3054,.9107];F=[20,.5,10,.5,40,.5,10,1]
def near(m,v):return m is not None and all(abs(m[k]-x)<=t for k,x,t in zip(("gain_db","gbw_mhz","pm_deg","power_mw"),v,(.2,.5,.5,.01)))
h=call("health");check("ngspice ready",h["problem"] is None,h["problem"] or "")
if h["process"]!="180":sys.exit("These tests expect PROCESS=180.")
for name,x,v in (("passing preset",P,(59.1,50.5,62.2,.775)),("failing start",F,(62.2,14.0,50.1,.187))):
    m=call("simulate",{"x":x}).get("metrics");check(name,near(m,v),m)
s=call("pvt",{"x":P})["summary"];check("sweep 5 of 9",s["n_pass"]==5 and s["n_conditions"]==9,s["n_pass"])
try:
 d=call("simulate",{"x":P,"powershell":True})
 log=pathlib.Path(d["folder"],"ngspice.log")
 check("PowerShell run",d["exit"]==0 and near(d.get("metrics"),(59.1,50.5,62.2,.775)) and log.exists(),"run "+d["run_id"]+" (compare with the new window)")
except Exception as e:check("PowerShell run",False,e)
def count():return subprocess.run(["tasklist"],capture_output=True,text=True).stdout.lower().count("ngspice_con")
before=count();call("optimise",{"seed":10,"budget":200});time.sleep(10);call("cancel",{});time.sleep(3)
s=call("optimise");check("cancel stops optimiser",not s["running"] and s["cancelled"]);check("no ngspice left behind",count()<=before)
sys.path.insert(0,str(pathlib.Path(__file__).parent/"backend"));import app
app.se.NGSPICE_BIN="missing_ngspice.exe";msg=app.problem();check("wrong path is explained",bool(msg) and "not found" in msg,msg)
