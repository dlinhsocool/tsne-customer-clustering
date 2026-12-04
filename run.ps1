$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$env:WSL_UTF8 = '1'              # wsl.exe prints UTF-16 by default, which breaks text matching
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PIP_NO_INPUT = '1'          # pip must never wait for keyboard input

$RootDir  = $PSScriptRoot.TrimEnd('\')
$AppPath  = Join-Path $RootDir 'app.py'
$StateDir = Join-Path $env:LOCALAPPDATA 'TSNE-Customer-Clustering'
$Port     = 8502
$Url      = "http://127.0.0.1:$Port"
$Distro   = 'Ubuntu-24.04'

# Only used when no installed Python can install the libraries.
$FallbackVersion = '3.13.17'
$FallbackUrl     = "https://www.python.org/ftp/python/$FallbackVersion/python-$FallbackVersion-amd64.exe"
$FallbackSha256  = '5da012101ba2e17113a9a1cd901e9ce1441086f2b7ecb5de06ec94163899a190'
$FallbackDir     = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python313'

New-Item -ItemType Directory -Path $StateDir -Force | Out-Null

function Write-Line([string]$Message) {
    # wsl.exe can leave the console in a mode where a new line does not return to column 0
    # ("staircase" output), so return the cursor explicitly.
    Write-Host ("`r" + $Message.TrimEnd())
}

function Invoke-Native([string]$FilePath, [string[]]$Arguments) {
    Write-Line "[RUN] $FilePath $($Arguments -join ' ')"
    $previous = $ErrorActionPreference
    try {
        # stderr text must not become a terminating error in PowerShell 5.1
        $ErrorActionPreference = 'Continue'
        & $FilePath @Arguments 2>&1 | ForEach-Object { Write-Line "$_" }
        $code = $LASTEXITCODE
    }
    catch {
        Write-Line "[ERROR] Could not start command: $($_.Exception.Message)"
        $code = 9009
    }
    finally { $ErrorActionPreference = $previous }
    Write-Line "[EXIT] $code"
    return [int]$code
}

# ---------- Environment checks ----------
# With QuickEdit on, one click inside the console starts a text selection that freezes the script
# until Enter is pressed. Turn it off for this window.
function Disable-QuickEdit {
    try {
        $api = Add-Type -Name ConsoleMode -Namespace Tsne -PassThru -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern IntPtr GetStdHandle(int id);
[DllImport("kernel32.dll")] public static extern bool GetConsoleMode(IntPtr handle, out uint mode);
[DllImport("kernel32.dll")] public static extern bool SetConsoleMode(IntPtr handle, uint mode);
'@
        $handle = $api::GetStdHandle(-10)                      # standard input
        [uint32]$mode = 0
        if ($api::GetConsoleMode($handle, [ref]$mode)) {
            # clear QUICK_EDIT (0x40), set EXTENDED_FLAGS (0x80) so that the change applies
            $new = [uint32](($mode -bor 0x80) -band (-bnot 0x40))
            $null = $api::SetConsoleMode($handle, $new)
        }
    }
    catch { Write-Line "[WARN] Could not disable QuickEdit: $($_.Exception.Message)" }
}

function Confirm-Environment {
    if ($env:USERNAME -eq 'WDAGUtilityAccount') {
        Write-Line '[OK] Running inside Windows Sandbox.'
        return
    }
    Write-Line '[WARN] This is NOT Windows Sandbox. Python, libraries, the VC++ runtime and possibly WSL'
    Write-Line '[WARN] will be installed directly on this computer.'
    $answer = Read-Host 'Continue? (y/N)'
    if ($answer -notmatch '^[yY]') { throw 'Cancelled by user.' }
}

function Test-PortOpen {
    $client = New-Object Net.Sockets.TcpClient
    try { $client.Connect('127.0.0.1', $Port); return $true }
    catch { return $false }
    finally { $client.Close() }
}

function Install-MsvcRuntime {
    $key = 'HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64'
    $info = Get-ItemProperty -Path $key -ErrorAction SilentlyContinue
    $missing = @('vcruntime140.dll', 'vcruntime140_1.dll', 'msvcp140.dll') | Where-Object {
        -not (Test-Path -LiteralPath (Join-Path ([Environment]::SystemDirectory) $_))
    }
    if ($null -ne $info -and $info.Installed -eq 1 -and -not $missing) {
        Write-Line '[OK] Visual C++ x64 runtime is already installed.'
        return
    }
    $installer = Join-Path $StateDir 'vc_redist.x64.exe'
    Invoke-WebRequest -UseBasicParsing -Uri 'https://aka.ms/vc14/vc_redist.x64.exe' -OutFile $installer
    $sig = Get-AuthenticodeSignature -LiteralPath $installer
    if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'Microsoft Corporation') {
        throw 'Visual C++ Redistributable signature validation failed.'
    }
    $p = Start-Process -FilePath $installer -ArgumentList '/install /quiet /norestart' -Verb RunAs -Wait -PassThru
    if (@(0, 1638, 3010) -notcontains $p.ExitCode) { throw "VC++ installer failed (exit $($p.ExitCode))." }
}

# ---------- Python discovery (any installed Python 3.8+, 64-bit) ----------
function Get-PythonInfo([string]$Exe) {
    $previous = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $out = & $Exe -c "import sys,struct; print('%d.%d.%d' % sys.version_info[:3], struct.calcsize('P')*8)" 2>$null
        if ($LASTEXITCODE -ne 0) { return $null }
        $parts = "$out".Trim().Split(' ')
        $version = [version]$parts[0]
        if ($version -lt [version]'3.8' -or $parts[1] -ne '64') { return $null }
        return [pscustomobject]@{ Exe = $Exe; Version = $version }
    }
    catch { return $null }
    finally { $ErrorActionPreference = $previous }
}

function Find-Pythons {
    $paths = @()
    if (Get-Command 'py.exe' -ErrorAction SilentlyContinue) {
        $previous = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        foreach ($line in @(& py.exe -0p 2>$null)) {
            if ("$line" -match '([A-Za-z]:\\.*python[\d.]*\.exe)\s*$') { $paths += $Matches[1] }
        }
        $ErrorActionPreference = $previous
    }
    foreach ($name in 'python.exe', 'python3.exe') {
        $paths += @(Get-Command $name -All -ErrorAction SilentlyContinue | ForEach-Object { $_.Source })
    }
    $patterns = @("$env:LOCALAPPDATA\Programs\Python\Python3*\python.exe", "$env:ProgramFiles\Python3*\python.exe")
    $paths += @(Get-Item -Path $patterns -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })

    $found = @($paths | Sort-Object -Unique | ForEach-Object { Get-PythonInfo $_ } | Where-Object { $_ })
    # newest first, one interpreter per minor version
    return @($found | Sort-Object Version -Descending |
             Group-Object { "$($_.Version.Major).$($_.Version.Minor)" } |
             ForEach-Object { $_.Group[0] } | Sort-Object Version -Descending)
}

function Install-FallbackPython {
    $exe = Join-Path $FallbackDir 'python.exe'
    if (-not (Test-Path -LiteralPath $exe)) {
        $installer = Join-Path $env:TEMP "python-$FallbackVersion-amd64.exe"
        Write-Line "[*] Downloading Python $FallbackVersion from python.org..."
        Invoke-WebRequest -UseBasicParsing -Uri $FallbackUrl -OutFile $installer
        if ((Get-FileHash -Algorithm SHA256 -LiteralPath $installer).Hash -ne $FallbackSha256) {
            throw 'Python installer SHA-256 checksum mismatch.'
        }
        $installArgs = "/quiet InstallAllUsers=0 Include_pip=1 Include_launcher=0 Include_test=0 PrependPath=0 TargetDir=`"$FallbackDir`""
        $p = Start-Process -FilePath $installer -ArgumentList $installArgs -Wait -PassThru
        if ($p.ExitCode -ne 0) { throw "Python installer failed (exit $($p.ExitCode))." }
    }
    $info = Get-PythonInfo $exe
    if ($null -eq $info) { throw "Python is not usable: $exe" }
    return $info
}

# Returns the venv python.exe once every library is installed for the requested mode (cuda | cpu).
function Initialize-WindowsEnv([string]$Mode) {
    $candidates = @(Find-Pythons)
    $tried = @()
    $fallbackUsed = $false
    while ($true) {
        $py = $candidates | Where-Object { $tried -notcontains $_.Exe } | Select-Object -First 1
        if ($null -eq $py) {
            if ($fallbackUsed) { break }
            $fallbackUsed = $true
            $py = Install-FallbackPython
            if ($tried -contains $py.Exe) { break }
        }
        $tried += $py.Exe
        Write-Line "[*] Trying Python $($py.Version): $($py.Exe)"
        $venv = Join-Path $StateDir "venv-win-py$($py.Version.Major).$($py.Version.Minor)"
        $venvPython = Join-Path $venv 'Scripts\python.exe'
        if (-not (Get-PythonInfo $venvPython)) {
            if (Test-Path -LiteralPath $venv) { Remove-Item -LiteralPath $venv -Recurse -Force }
            if ((Invoke-Native $py.Exe @('-m', 'venv', $venv)) -ne 0) { continue }
        }
        $code = Invoke-Native $venvPython @((Join-Path $RootDir 'deps.py'), '--mode', $Mode)
        if ($code -eq 0) { return $venvPython }
        if ($code -eq 12) { throw 'PyTorch cannot use CUDA on this machine.' }
        Write-Line "[WARN] Libraries could not be installed on Python $($py.Version); trying another Python."
    }
    throw 'No Python version could install the required libraries.'
}

# ---------- WSL2 ----------
# Installed WSL2 distros that use apt (Ubuntu/Debian), best choice first.
function Find-WslDistro {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $lines = @(& wsl.exe --list --verbose 2>$null)
    $ErrorActionPreference = $previous
    $found = @(foreach ($line in $lines) {
        # older wsl.exe ignores WSL_UTF8 and prints UTF-16, which leaves NUL characters
        $text = "$line" -replace "`0", ''
        if ($text -match '^\s*(\*)?\s*(\S+)\s+.*\s([12])\s*$') {
            [pscustomobject]@{ Name = $Matches[2]; Default = ($Matches[1] -eq '*'); Version = $Matches[3] }
        }
    })
    $usable = @($found | Where-Object { $_.Version -eq '2' -and $_.Name -match '^(Ubuntu|Debian)' })
    $ordered = @($usable | Where-Object { $_.Name -eq $env:TSNE_WSL_DISTRO }) +
               @($usable | Where-Object { $_.Default }) +
               @($usable | Where-Object { $_.Name -match '^Ubuntu' } | Sort-Object Name -Descending) +
               $usable
    if ($ordered.Count -gt 0) { return $ordered[0].Name }
    return $null
}

function Initialize-Wsl {
    if (-not (Get-Command 'wsl.exe' -ErrorAction SilentlyContinue)) { throw 'wsl.exe is not available.' }
    $existing = Find-WslDistro
    if ($existing) {
        $script:Distro = $existing
        Write-Line "[OK] Using the installed WSL2 distribution: $existing"
    }
    else {
        Write-Line "[*] No WSL2 Ubuntu/Debian distribution found. Installing $Distro (a restart may be required)..."
        if ((Invoke-Native 'wsl.exe' @('--install', '--distribution', $Distro, '--no-launch', '--web-download')) -ne 0) {
            throw 'WSL installation failed or requires a restart.'
        }
    }
    if ((Invoke-Native 'wsl.exe' @('-d', $Distro, '--user', 'root', '--exec', 'true')) -ne 0) {
        throw 'The WSL distribution is not ready.'
    }
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $out = @(& wsl.exe -d $Distro --user root --exec wslpath -u $RootDir 2>$null)
    $ErrorActionPreference = $previous
    if ($out.Count -eq 0) { throw 'Could not map the project folder into WSL.' }
    return "$($out[-1])".Trim()
}

# ---------- Application ----------
function Wait-Ready($Process) {
    $deadline = (Get-Date).AddMinutes(3)
    while ((Get-Date) -lt $deadline) {
        if ($Process.HasExited) { throw "Streamlit exited early (code $($Process.ExitCode))." }
        try {
            $r = Invoke-WebRequest -UseBasicParsing -Uri "$Url/_stcore/health" -TimeoutSec 3
            if ($r.StatusCode -eq 200) { return }
        }
        catch { }
        Start-Sleep -Seconds 2
    }
    throw 'Streamlit did not become ready within 3 minutes.'
}

function Stop-App($Process, [string]$WslRoot) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    if ($WslRoot) { & wsl.exe -d $Distro --user root --cd $WslRoot --exec bash ./run_wsl.sh --stop 2>&1 | Out-Null }
    if ($Process -and -not $Process.HasExited) { & taskkill.exe /PID $Process.Id /T /F 2>&1 | Out-Null }
    $ErrorActionPreference = $previous
    for ($i = 0; $i -lt 10 -and (Test-PortOpen); $i++) { Start-Sleep -Seconds 1 }
}

# Stops a Streamlit left over inside WSL (only the PID that run_wsl.sh recorded).
function Stop-OldWslApp {
    if (-not (Get-Command 'wsl.exe' -ErrorAction SilentlyContinue)) { return }
    $distroName = Find-WslDistro
    if (-not $distroName) { return }
    Write-Line "[*] Port $Port is busy; stopping the previous application in WSL..."
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $path = @(& wsl.exe -d $distroName --user root --exec wslpath -u $RootDir 2>$null)
    if ($path.Count -gt 0) {
        & wsl.exe -d $distroName --user root --cd "$($path[-1])".Trim() --exec bash ./run_wsl.sh --stop 2>&1 | Out-Null
    }
    $ErrorActionPreference = $previous
    for ($i = 0; $i -lt 10 -and (Test-PortOpen); $i++) { Start-Sleep -Seconds 1 }
}

# Setup + start one mode. Throws on any failure so the caller can try the next mode.
function Invoke-Mode([string]$Mode) {
    $process = $null
    $wslRoot = $null
    try {
        if ($Mode -eq 'wsl') {
            $wslRoot = Initialize-Wsl
            # Installation has no time limit; the 3-minute limit only covers startup.
            $code = Invoke-Native 'wsl.exe' @('-d', $Distro, '--user', 'root', '--cd', $wslRoot, '--exec', 'bash', './run_wsl.sh', '--setup')
            if ($code -ne 0) { throw "WSL setup failed (exit $code)." }
            $arguments = "-d $Distro --user root --cd `"$wslRoot`" --exec bash ./run_wsl.sh --run"
            $exe = 'wsl.exe'
        }
        else {
            $exe = Initialize-WindowsEnv ($Mode -replace '^win', '')
            $arguments = "-m streamlit run `"$AppPath`" --server.port $Port --server.address 127.0.0.1 --server.headless true"
        }
        if (Test-PortOpen) { throw "Port $Port is already in use." }
        # -NoNewWindow ties the app to this console: closing the window also ends it.
        # The application's output and errors appear in this window; nothing is written to disk.
        $process = Start-Process -FilePath $exe -ArgumentList $arguments -NoNewWindow -PassThru
        $null = $process.Handle   # keeps ExitCode readable in PowerShell 5.1
        Wait-Ready $process
        Write-Line "[OK] Mode '$Mode' is ready at $Url (PID $($process.Id))."
        Start-Process $Url
        Write-Line '[INFO] To stop the application, close this window. Pressing Enter does nothing.'
        # Polling (not WaitForExit) lets Ctrl+C still reach the finally block.
        while (-not $process.HasExited) { Start-Sleep -Seconds 1 }
        throw "STOPPED: the application ended by itself (exit $($process.ExitCode))."
    }
    finally {
        if ($process) { Stop-App $process $wslRoot; Write-Line '[OK] Application stopped.' }
    }
}

# ---------- Main ----------
try {
    foreach ($file in 'app.py', 'run_wsl.sh', 'deps.py') {
        if (-not (Test-Path -LiteralPath (Join-Path $RootDir $file))) { throw "$file was not found in $RootDir" }
    }
    Write-Line "TSNE CUSTOMER CLUSTERING | Repository: $RootDir"
    Disable-QuickEdit
    Confirm-Environment
    if (Test-PortOpen) { Stop-OldWslApp }
    if (Test-PortOpen) { throw "Port $Port is already in use. Stop the old application first." }
    Install-MsvcRuntime

    $hasGpu = $false
    if (Get-Command 'nvidia-smi.exe' -ErrorAction SilentlyContinue) {
        $hasGpu = ((Invoke-Native 'nvidia-smi.exe' @('-L')) -eq 0)
    }
    $modes = @('wincpu')
    if ($hasGpu) { $modes = @('wsl', 'wincuda', 'wincpu') }

    foreach ($mode in $modes) {
        try {
            Write-Line "========== MODE: $mode =========="
            Disable-QuickEdit
            Invoke-Mode $mode
            exit 0
        }
        catch {
            if ($_.Exception.Message -like 'STOPPED:*') { throw }
            Write-Line "[WARN] Mode '$mode' failed: $($_.Exception.Message)"
        }
    }
    throw 'All runtime modes failed.'
}
catch {
    Write-Line "[ERROR] $($_.Exception.Message)"
    exit 1
}
