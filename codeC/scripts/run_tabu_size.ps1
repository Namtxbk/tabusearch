# So sanh anh huong cua kich thuoc tabu co so (tau0) toi hieu qua thuat toan.
# Dung chien luoc "seq" (tot hon random theo thuc nghiem truoc) co dinh, quet tau0 qua nhieu gia tri,
# moi gia tri chay voi nhieu seed, tren TAT CA file trong data\.
#
# Cach dung (PowerShell, trong thu muc codeC):
#   .\scripts\run_tabu_size.ps1                              # tau0 in (3,5,7,9,11,15), 5 seed, chay song song
#   .\scripts\run_tabu_size.ps1 -Sequential                   # chay lan luot (do thoi gian chinh xac hon)
#   .\scripts\run_tabu_size.ps1 -TabuSizes 3,5,7,9 -Seeds 1,2,3
# Neu bi chan chay script: Set-ExecutionPolicy -Scope Process Bypass

param(
    [int[]]$TabuSizes = @(3, 5, 7, 9, 11, 15),
    [int[]]$Seeds = @(1, 2, 3, 4, 5),
    [int]$Sample = 1000,
    [int]$TimeLimit = 3000,
    [string]$Mode = "seq",
    [switch]$Sequential
)

Set-Location (Split-Path $PSScriptRoot -Parent)   # ve thu muc codeC
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"

Write-Host "[1/3] Build solver.exe ..."
g++ -std=c++17 -O2 -static main.cpp -o solver.exe
if ($LASTEXITCODE -ne 0) { Write-Host "Build THAT BAI."; exit 1 }

Write-Host "[2/3] Chay mode=$Mode voi tau0 in $($TabuSizes -join ','), seeds=$($Seeds -join ',') ..."
New-Item -ItemType Directory -Force logs | Out-Null
$procs = @()
foreach ($tb in $TabuSizes) {
    foreach ($s in $Seeds) {
        $solverArgs = "--mode=$Mode --sample=$Sample --seed=$s --time=$TimeLimit --iter=1000000000 --tabu=$tb"
        $log = "logs\${Mode}_tabu${tb}_seed$s.log"
        if ($Sequential) {
            Write-Host "  - tabu=$tb seed $s"
            Start-Process -FilePath .\solver.exe -ArgumentList $solverArgs -NoNewWindow -Wait -RedirectStandardOutput $log
        } else {
            $procs += Start-Process -FilePath .\solver.exe -ArgumentList $solverArgs -NoNewWindow -PassThru -RedirectStandardOutput $log
        }
    }
}
if (-not $Sequential) {
    Write-Host "  Dang chay $($procs.Count) tien trinh song song, xem tien do trong thu muc logs\ ..."
    $procs | Wait-Process
}

Write-Host "[3/3] Tong hop ket qua ..."
python report\tong_hop_tabu_size.py $Mode $Sample ($TabuSizes -join ',') ($Seeds -join ',')
Write-Host "Xong. Ket qua: report\so_sanh_tabu_size.md, report\so_sanh_tabu_size.csv"
