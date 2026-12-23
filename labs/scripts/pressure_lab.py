"""Concurrent HTTP/SSE pressure and client-disconnect probe with strict stream/cancel gates."""
from __future__ import annotations
import argparse, concurrent.futures, json, math, time, urllib.request
from pathlib import Path

def get_health(base_url):
    with urllib.request.urlopen(base_url.rstrip("/")+"/health",timeout=10) as response:
        return json.loads(response.read().decode("utf-8"))

def post(url, payload, stream=False, cancel_after_first=False):
    body=json.dumps(payload).encode("utf-8")
    request=urllib.request.Request(url,data=body,headers={"Content-Type":"application/json"})
    start=time.perf_counter(); lines=[]
    with urllib.request.urlopen(request,timeout=120) as response:
        if cancel_after_first:
            response.readline(); return {"latency_ms":round((time.perf_counter()-start)*1000,2),"cancelled":True}
        if stream:
            for raw in response:
                line=raw.decode("utf-8").strip()
                if line: lines.append(line)
            done=bool(lines and lines[-1]=="data: [DONE]")
            return {"latency_ms":round((time.perf_counter()-start)*1000,2),"events":len(lines),"done":done}
        payload_out=json.loads(response.read().decode("utf-8"))
        return {"latency_ms":round((time.perf_counter()-start)*1000,2),"text_len":len(payload_out.get("text",""))}

def percentile(values,q):
    if not values: return None
    ordered=sorted(values); return ordered[max(0,math.ceil(q*len(ordered))-1)]

def run_group(url,clients,requests,stream,max_new_tokens):
    def one(i):
        try:
            result=post(url,{"text":f"user: hello {i}","max_new_tokens":max_new_tokens,"temperature":0},stream=stream)
            if stream and not result.get("done"):
                return {"ok":False,"error":"SSE stream missing [DONE]",**result}
            if not stream and result.get("text_len",0)<=0:
                return {"ok":False,"error":"empty generation",**result}
            return {"ok":True,**result}
        except Exception as exc: return {"ok":False,"error":f"{type(exc).__name__}: {exc}"}
    start=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as pool:
        futures=[pool.submit(one,i) for i in range(clients*requests)]
        results=[f.result() for f in futures]
    elapsed=time.perf_counter()- start; ok=[r for r in results if r["ok"]]
    return {"clients":clients,"requests_per_client":requests,"stream":stream,"max_new_tokens":max_new_tokens,
            "elapsed_seconds":round(elapsed,3),"success":len(ok),"errors":len(results)-len(ok),
            "throughput_rps":round(len(ok)/elapsed,3),"p50_ms":percentile([r["latency_ms"] for r in ok],0.5),
            "p95_ms":percentile([r["latency_ms"] for r in ok],0.95),"results":results}

def evaluate_status(report,expect_cancel):
    stream_ok=report["stream"]["errors"]==0 and all(r.get("done") for r in report["stream"]["results"] if r.get("ok"))
    normal_ok=report["normal"]["errors"]==0
    baseline=report["baseline_4_tokens"]["latency_ms"]; follow=report["disconnect"]["followup_request"]["latency_ms"]
    cancel_observed=follow < baseline*1.5
    health_flag=bool(report["health"].get("cancel_on_disconnect"))
    cancel_ok=(health_flag and cancel_observed) if expect_cancel else True
    return {"status":"passed" if normal_ok and stream_ok and cancel_ok else "failed",
            "normal_ok":normal_ok,"stream_done_ok":stream_ok,"expect_cancel":expect_cancel,
            "health_cancel_flag":health_flag,"cancel_observed":cancel_observed,
            "cancel_threshold_ms":round(baseline*1.5,2),"followup_ms":follow}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--url",default="http://127.0.0.1:8010")
    p.add_argument("--clients",type=int,default=4); p.add_argument("--requests",type=int,default=4)
    p.add_argument("--stream-clients",type=int,default=2); p.add_argument("--stream-requests",type=int,default=2)
    p.add_argument("--max-new-tokens",type=int,default=8); p.add_argument("--cancel-tokens",type=int,default=256)
    p.add_argument("--out",default=".runs/pressure.json"); p.add_argument("--expect-cancel",action="store_true"); args=p.parse_args()
    health=get_health(args.url);baseline=post(args.url+"/generate",{"text":"user: hello","max_new_tokens":4})
    report={"health":health,"baseline_4_tokens":baseline,
            "normal":run_group(args.url+"/generate",args.clients,args.requests,False,args.max_new_tokens),
            "stream":run_group(args.url+"/generate/stream",args.stream_clients,args.stream_requests,True,args.max_new_tokens)}
    cancel=post(args.url+"/generate/stream",{"text":"user: hello","max_new_tokens":args.cancel_tokens},cancel_after_first=True)
    follow=post(args.url+"/generate",{"text":"user: hello","max_new_tokens":4})
    report["disconnect"]={"cancel_after_first_event":cancel,"followup_request":follow,
        "interpretation":"Cancellation gate requires health flag and follow-up latency below 1.5x idle baseline; it is a functional probe, not a production guarantee.",
        "known_limitation":"Cancellation is request-scoped and cooperative; the global lock still serializes active requests." if args.expect_cancel else "The server uses a global lock and does not explicitly cancel model.generate when the SSE client disconnects."}
    report.update(evaluate_status(report,args.expect_cancel))
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k not in {"normal","stream"}},ensure_ascii=False,indent=2))
    for name in ["normal","stream"]:
        print(name,json.dumps({k:v for k,v in report[name].items() if k!="results"},ensure_ascii=False))
    if report["status"]!="passed": raise SystemExit(1)
if __name__=="__main__": main()
