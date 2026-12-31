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
foreach ($j in $jobs) {
  $word = $null
  try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $doc = $word.Documents.Open($j.docx, $false, $true)
    $doc.Repaginate()
    $pages = $doc.ComputeStatistics(2)
    $doc.ExportAsFixedFormat($j.pdf, 17, $false, 0, 0, 1, 1, 0, $true, $true, 0, $true, $true, $false)
    $doc.Close(0)
    Write-Output ("Exported {0} pages -> {1}" -f $pages, $j.pdf)
  } finally {
    if ($null -ne $word) { try { $word.Quit() } catch {} }
  }
}
