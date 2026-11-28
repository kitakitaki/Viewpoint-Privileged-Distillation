$ErrorActionPreference = 'Stop'
$python = 'D:\Ananconda\envs\sdc-depth\python.exe'
while (-not (Test-Path -LiteralPath 'runs/depth_anything_v14/rgb_only_demo/inference.json')) {
    Start-Sleep -Seconds 20
}
& $python -u scripts/evaluate_dense_strong_v14.py *> runs/depth_anything_v14/dense_diagnostic.log
if ($LASTEXITCODE -ne 0) { Get-Content runs/depth_anything_v14/dense_diagnostic.log -Tail 20; exit $LASTEXITCODE }
& $python scripts/report_strong_prior_v14.py *> runs/depth_anything_v14/final_report.log
if ($LASTEXITCODE -ne 0) { Get-Content runs/depth_anything_v14/final_report.log -Tail 20; exit $LASTEXITCODE }
& $python scripts/check_bilingual_paper.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $python scripts/build_chinese_reading_copy.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$env:Path = 'E:\Program Files\Git\usr\bin;' + $env:Path
& $python scripts/build_bilingual_paper.py build manuscript/chinese/paper_zh.tex --engine xelatex --timeout 180 --publish manuscript/论文中文版.pdf --overwrite *> runs/depth_anything_v14/build_zh.log
if ($LASTEXITCODE -ne 0) { Get-Content runs/depth_anything_v14/build_zh.log -Tail 25; exit $LASTEXITCODE }
& $python scripts/build_bilingual_paper.py build manuscript/paper.tex --engine pdflatex --timeout 180 *> runs/depth_anything_v14/build_en.log
if ($LASTEXITCODE -ne 0) { Get-Content runs/depth_anything_v14/build_en.log -Tail 25; exit $LASTEXITCODE }
Write-Output 'V14_REPORT_AND_PDF_BUILD_COMPLETE'
