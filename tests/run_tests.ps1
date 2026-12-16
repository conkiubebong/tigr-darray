# Runs the tigr_darray tests from a clean checkout. The checks compare with NumPy.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tests\run_tests.ps1 [-Daomai <daomai.exe>] [-Python <python.exe>]
param([string]$Daomai = 'daomai', [string]$Python = '')
$modules = 'numpy'
$packages = 'numpy'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

# The oracles are Python. Without -Python, take the first interpreter that has the packages.
$candidates = @($Python)
if (-not $Python) {
    $candidates = @('python', 'python3') + @(Get-ChildItem "$env:LOCALAPPDATA\Programs\Python\Python3*\python.exe" -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
}
$Python = $null
foreach ($c in $candidates) {
    try { & $c -c "import $modules" 2>$null | Out-Null; if ($LASTEXITCODE -eq 0) { $Python = $c; break } } catch { }
}
if (-not $Python) { Write-Host "FAILED: no Python with these modules: $modules (install $packages, or pass -Python <python.exe>)"; exit 1 }

$work = Join-Path ([IO.Path]::GetTempPath()) ('tigr-test-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force $work | Out-Null
$fail = 0
function Step([string]$name, [scriptblock]$body) {
    Write-Host "== $name"
    $global:LASTEXITCODE = 0
    & $body
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $name (exit $LASTEXITCODE)"; $script:fail++ }
}
function Build([string]$source, [string]$name, [string[]]$flags) {
    $exe = Join-Path $work "$name.exe"
    Step "build $name" { & $Daomai build $source --path . @flags -o $exe | Out-Host }
    return $exe
}

try {
    $rel = @('--strict', '--release')
    $array = Build 'tests/array_driver.tg' 'array' $rel
    Step 'check_array' { & $Python -B tests/check_array.py $array }
    $join = Build 'tests/join_driver.tg' 'join' ($rel + '--mem-stats' + '--mem-debug')
    Step 'check_join' { & $Python -B tests/check_join.py $join --memory }
    $matrix = Build 'tests/matrix_driver.tg' 'matrix' $rel
    Step 'check_matrix' { & $Python -B tests/check_matrix.py $matrix }
    $matmul = Build 'tests/matmul_driver.tg' 'matmul' ($rel + '--mem-stats')
    Step 'check_matmul' { & $Python -B tests/check_matmul.py $matmul --memory }
    foreach ($n in 'order', 'fft') {
        $exe = Build "tests/${n}_driver.tg" $n $rel
        $mem = Build "tests/${n}_driver.tg" "$n-mem" ($rel + '--mem-stats' + '--mem-debug')
        Step "check_$n" { & $Python -B "tests/check_$n.py" $exe --mem-driver $mem }
    }
    $linalg = Build 'tests/linalg_driver.tg' 'linalg' ($rel + '--mem-stats' + '--mem-debug')
    Step 'check_linalg' { & $Python -B tests/check_linalg.py $linalg --memory }
    $npy = Build 'tests/npy_driver.tg' 'npy' ($rel + '--mem-stats' + '--mem-debug')
    $npyView = Build 'tests/npy_view_driver.tg' 'npy-view' ($rel + '--mem-stats' + '--mem-debug')
    Step 'check_npy' { & $Python -B tests/check_npy.py $npy --view-driver $npyView --memory }
    $view = Build 'tests/view_driver.tg' 'view' @('--release')
    Step 'check_view' { & $Python -B tests/check_view.py $view }
    $reduce = Build 'tests/reduce_driver.tg' 'reduce' ($rel + '--mem-stats')
    Step 'check_reduce' { & $Python -B tests/check_reduce.py $reduce --mem-driver $reduce }
    $reduceView = Build 'tests/reduce_view_driver.tg' 'reduce-view' @('--release')
    Step 'check_reduce_view' { & $reduceView }
} finally {
    Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
}
if ($fail) { Write-Host "$fail step(s) failed"; exit 1 }
Write-Host 'tigr_darray: all tests passed'
exit 0
