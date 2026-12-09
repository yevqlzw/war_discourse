# Render presentation/slides.html to exam_12.pdf and a PNG preview of all slides (stacked) with Edge headless.
# Run from the repository root:  powershell -File presentation/render.ps1
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$edge = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
$html = Join-Path $here "slides.html"
$src  = "file:///" + ($html -replace "\\", "/")
$pdf  = Join-Path $here "exam_12.pdf"
$png  = Join-Path $env:TEMP "exam_12_preview.png"   # preview stays out of the repo

# one 720 px tall window per slide, so the screenshot shows the whole deck
$slides = ([regex]::Matches((Get-Content $html -Raw -Encoding utf8), '<section class="slide')).Count
$height = 720 * $slides

& $edge --headless --disable-gpu --no-pdf-header-footer --print-to-pdf="$pdf" $src | Out-Null
& $edge --headless --disable-gpu --hide-scrollbars --window-size=1280,$height --screenshot="$png" $src | Out-Null
Write-Host "saved $pdf ($slides slides)"
Write-Host "saved $png"
