param(
  [switch]$SkipRag,
  [string]$Python = ''
)
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
if(-not $Python){
  # 整个仓库共用仓库根的一份 .venv：先看脚本自己目录，再向上逐级找，
  # 不回退到系统 python（系统解释器通常没有 torch，会在后续步骤给出令人误解的失败）。
  $probe=$root
  while($probe){
    $candidate=Join-Path $probe '.venv\Scripts\python.exe'
    if(Test-Path -LiteralPath $candidate){ $Python=$candidate; break }
    $next=Split-Path $probe -Parent
    if(-not $next -or $next -eq $probe){ break }
    $probe=$next
  }
}
if(-not $Python -or -not (Test-Path -LiteralPath $Python)){
  throw "未找到共享解释器：请先在仓库根创建 .venv 并安装 labs/requirements.txt，或显式传 -Python <python.exe 路径>。"
}
# RAG 扩展模块固定在仓库根的 extensions/rag。先在脚本父目录找，找不到就向上逐级找同名目录；
# 都找不到就明确报错，不去猜别的位置。
$ragRoot=$null
$probe=Split-Path $root -Parent
while($probe){
  $candidate=Join-Path $probe 'extensions\rag'
  if(Test-Path -LiteralPath (Join-Path $candidate 'rag.py')){ $ragRoot=$candidate; break }
  $next=Split-Path $probe -Parent
  if(-not $next -or $next -eq $probe){ break }
  $probe=$next
}
if(-not $ragRoot){ throw "RAG extension not found: expected extensions/rag/rag.py somewhere above $root" }
$env:RAG_REPO_ROOT=$ragRoot

# Refuse before writing anything if a previous run's core artifacts exist.
$occupied=@('.runtime/models/tiny-llama','.runtime/output/lora-cpu','.runtime/models/tiny-llama-merged') | Where-Object { Test-Path -LiteralPath (Join-Path $root $_) }
if($occupied.Count -gt 0){ throw ("Refusing to overwrite existing artifacts: "+($occupied -join ', ')) }

function Invoke-Py {
  param([string[]]$Arguments)
  & $Python @Arguments
  if($LASTEXITCODE -ne 0){ throw "Python command failed with exit code $LASTEXITCODE : $Python $($Arguments -join ' ')" }
}

Push-Location $root
try {
  Invoke-Py @('scripts/environment_probe.py','--json','.runs/environment.json')
  Invoke-Py @('scripts/model_lab.py','prepare')
  Invoke-Py @('scripts/model_lab.py','inspect')
  Invoke-Py @('scripts/model_lab.py','generate','--max-new-tokens','4')
  Invoke-Py @('scripts/data_lab.py')
  Invoke-Py @('scripts/train_lora.py','--config','configs/train_lora_cpu.json')
  Invoke-Py @('scripts/eval_lab.py','--model','.runtime/models/tiny-llama','--adapter','.runtime/output/lora-cpu','--out','.runs/eval-lora.json')
  Invoke-Py @('scripts/merge_lora.py')
  Invoke-Py @('scripts/model_lab.py','inspect','--model','.runtime/models/tiny-llama-merged')
  Invoke-Py @('scripts/quant_lab.py')
  Invoke-Py @('scripts/qlora_preflight.py')
  if(-not $SkipRag){
    Invoke-Py @('scripts/rag_bridge.py','prepare-index','--mode','hash')
    $job=Start-Job -ScriptBlock { param($py,$dir) Set-Location $dir; & $py scripts/serve.py --model .runtime/models/tiny-llama-merged --port 8010 } -ArgumentList $Python,$root
    try {
      $ready=$false
      for($i=0;$i -lt 30;$i++){ try { $h=Invoke-RestMethod http://127.0.0.1:8010/health -TimeoutSec 2; if($h.status -eq 'ready'){ $ready=$true; break } } catch {}; Start-Sleep -Milliseconds 500 }
      if(-not $ready){ throw 'Server did not become ready' }
      Invoke-Py @('scripts/rag_bridge.py','ask','--mode','hash','--query','What course am I learning?','--max-new-tokens','4')
      Invoke-Py @('scripts/pressure_lab.py','--clients','4','--requests','4','--stream-clients','2','--stream-requests','2','--max-new-tokens','8','--cancel-tokens','256')
      Invoke-RestMethod -Uri http://127.0.0.1:8010/generate -Method Post -ContentType 'application/json' -Body '{"text":"user: hello","max_new_tokens":4}' | ConvertTo-Json
    } finally { Stop-Job $job; Remove-Job $job }
  }
  Write-Output "SMOKE_OK SkipRag=$SkipRag"
} finally { Pop-Location }
