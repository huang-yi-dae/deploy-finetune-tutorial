param(
    # 不用 ValidateSet：参数校验失败时 PowerShell 会打一屏错误（含 CategoryInfo、
    # FullyQualifiedErrorId），与"预期内失败只打印一行"的约定不符，改为脚本内校验。
    [string]$Action = 'check',
    # 只启动服务、不打开浏览器（转发 app.py 的 --no-browser）。
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$validActions = @('check', 'finetune', 'index', 'serve')
if ($validActions -notcontains $Action) {
    Write-Host ("Unknown -Action '$Action'. Use one of: " + ($validActions -join ', ') + '.') -ForegroundColor Red
    exit 2
}
# 环境约定：整个仓库共用仓库根的一份 .venv（本模块不单独建 venv）。
# 先在模块目录找，找不到就向上逐级找；都不存在时明确报错，不静默回退到系统 python。
$taskRoot = $PSScriptRoot
$taskPython = Join-Path $taskRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $taskPython)) {
    $probe = $taskRoot
    while ($probe -and -not (Test-Path -LiteralPath $taskPython)) {
        $parent = Split-Path $probe -Parent
        if (-not $parent -or $parent -eq $probe) { break }
        $probe = $parent
        $taskPython = Join-Path $probe '.venv\Scripts\python.exe'
    }
}
if (-not (Test-Path -LiteralPath $taskPython)) {
    # 预期内的环境问题：一行说明 + 原退出码，不抛 PowerShell 错误记录。
    Write-Host 'Missing shared .venv at the repository root; create it and install requirements.txt, then retry.' -ForegroundColor Red
    exit 1
}

Push-Location -LiteralPath $taskRoot
try {
    if ($Action -eq 'index') {
        # 只校验人工 corpus 与 Embedding，然后建索引；不训练、不下载模型。
        & $taskPython (Join-Path $taskRoot 'app.py') index
        if ($LASTEXITCODE -ne 0) {
            # 失败原因 app.py 已写到 stderr；这里只保留退出码，不再抛异常堆栈。
            Write-Host "Index build failed (exit $LASTEXITCODE); see the reason above." -ForegroundColor Red
            exit $LASTEXITCODE
        }
        return
    }

    if ($Action -eq 'serve') {
        $port = [int](& $taskPython -c "import app; print(app.load_config().port)")
        if ($LASTEXITCODE -ne 0) {
            Write-Host 'Cannot read the server port from app.yaml.' -ForegroundColor Red
            exit 2
        }
        $url = "http://127.0.0.1:$port"
        $existing = $false
        try {
            $status = Invoke-RestMethod -Uri "$url/api/status" -TimeoutSec 2 -ErrorAction Stop
            $fields = @($status.PSObject.Properties.Name)
            if (($fields -contains 'ollama_ready') -and ($fields -contains 'models') -and
                ($fields -contains 'index') -and ($fields -contains 'settings') -and
                ($fields -contains 'generation')) {
                $existing = $true
            } else {
                # 端口上不是本项目：只说明情况，不动对方进程。
                Write-Host "Port $port is occupied by another program; not stopping it." -ForegroundColor Red
                exit 4
            }
        } catch {
            if ($_.Exception.Message -like "*occupied by another program*") { exit 4 }
        }
        if ($existing) {
            Write-Host "Existing project service detected: $url"
            if (-not $NoBrowser) { Start-Process $url }
            return
        }

        # 端口被别的程序占用时只报错，不关闭对方。
        $probe = [System.Net.Sockets.TcpClient]::new()
        try {
            $async = $probe.BeginConnect('127.0.0.1', $port, $null, $null)
            if ($async.AsyncWaitHandle.WaitOne(800) -and $probe.Connected) {
                Write-Host "Port $port is occupied by another program; not starting or stopping it." -ForegroundColor Red
                exit 4
            }
        } finally {
            $probe.Close()
        }

        # 页面由 app.py 同一后端提供；就绪后由 app.py 打开浏览器（-NoBrowser 时只起服务）。
        $serveArgs = @((Join-Path $taskRoot 'app.py'), 'serve')
        if ($NoBrowser) { $serveArgs += '--no-browser' }
        & $taskPython @serveArgs
        if ($LASTEXITCODE -ne 0) {
            Write-Host "Serve exited with code $LASTEXITCODE." -ForegroundColor Red
            exit $LASTEXITCODE
        }
        return
    }

    & $taskPython (Join-Path $taskRoot 'check_data.py')
    if ($LASTEXITCODE -ne 0) {
        Write-Host 'Data preflight failed; fine-tuning was not started.' -ForegroundColor Red
        exit $LASTEXITCODE
    }
    if ($Action -eq 'finetune') {
        $taskOutput = Join-Path $taskRoot ('output\chat_lora_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
        if (Test-Path -LiteralPath $taskOutput) {
            Write-Host 'Output already exists; refusing to overwrite.' -ForegroundColor Red
            exit 1
        }
        Write-Host "LoRA output: $taskOutput"
        & $taskPython -m llamafactory.cli train (Join-Path $taskRoot 'finetune.yaml') "output_dir=$taskOutput"
        if ($LASTEXITCODE -ne 0) {
            Write-Host 'Fine-tuning did not finish successfully; preserve its logs and output.' -ForegroundColor Red
            exit $LASTEXITCODE
        }
    }
} finally {
    Pop-Location
}
