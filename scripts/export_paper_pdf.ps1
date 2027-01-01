# Export manuscript and supplementary DOCX to PDF via Microsoft Word COM.
# Uses a fresh Word process per file and opens documents READ-ONLY (no ~$ lock files,
# no DOCX rewrite, avoids save prompts) and closes Word cleanly via Quit().
param(
    [string]$Root = "E:\Hexagon\InspectStudio\paper\infofield_mif_arm"
)

$ErrorActionPreference = 'Stop'
$jobs = @(
  @{ docx = (Join-Path $Root 'manuscript\MIF_ARM_Manuscript.docx'); pdf = (Join-Path $Root 'manuscript\MIF_ARM_Manuscript.pdf') },
  @{ docx = (Join-Path $Root 'supplementary\Supplementary_Information.docx'); pdf = (Join-Path $Root 'supplementary\Supplementary_Information.pdf') }
)
# Proven minimal recipe: single shared Word instance, read-only Open, 2-arg ExportAsFixedFormat.
# Avoid Repaginate() and long optional-argument lists which can trigger hidden layout/COM stalls.
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
  foreach ($j in $jobs) {
    $doc = $word.Documents.Open($j.docx, $false, $true)
    $doc.ExportAsFixedFormat($j.pdf, 17)
    $pages = $doc.ComputeStatistics(2)
    $doc.Close($false)
    Write-Output ("Exported {0} pages -> {1}" -f $pages, $j.pdf)
  }
} finally {
  try { $word.Quit() } catch {}
}
