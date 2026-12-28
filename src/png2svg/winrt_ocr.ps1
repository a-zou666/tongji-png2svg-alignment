[CmdletBinding(DefaultParameterSetName='Files')]
param(
    [Parameter(Mandatory=$true, Position=0, ParameterSetName='Files')][string]$HPath,
    [Parameter(Position=1, ParameterSetName='Files')][string]$VPath = "",
    [Parameter(Mandatory=$true, ParameterSetName='Batch')][switch]$BatchStdin
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Media.Ocr, ContentType=WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}
$lang = New-Object Windows.Globalization.Language('zh-Hans-CN')
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
if ($null -eq $engine) {
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
}
if ($null -eq $engine) { throw 'WinRT OCR has no available recognition language.' }

function Read-OcrBitmap($Bitmap) {
    try {
        return Await ($engine.RecognizeAsync($Bitmap)) ([Windows.Media.Ocr.OcrResult])
    } finally {
        $Bitmap.Dispose()
    }
}

if ($BatchStdin) {
    # Little-endian uint32 count, then (width, height, byte count) and packed Gray8.
    # Each output line is a page. Word rows are [line, text, x, y, width, height].
    $reader = [System.IO.BinaryReader]::new([Console]::OpenStandardInput())
    try {
        $count = $reader.ReadUInt32()
        if ($count -lt 1 -or $count -gt 16) { throw 'Invalid OCR frame count.' }
        $limit = [Math]::Min(2048, [int][Windows.Media.Ocr.OcrEngine]::MaxImageDimension)
        for ($i = 0; $i -lt $count; $i++) {
            $width = $reader.ReadUInt32()
            $height = $reader.ReadUInt32()
            $length = $reader.ReadUInt32()
            if ($width -lt 1 -or $height -lt 1 -or $width -gt $limit -or $height -gt $limit -or
                $length -ne $width * $height) {
                throw "Invalid Gray8 dimensions or byte count in frame $i."
            }
            $bytes = $reader.ReadBytes($length)
            if ($bytes.Length -ne $length) { throw "Truncated Gray8 frame $i." }
            $buffer = [System.Runtime.InteropServices.WindowsRuntime.WindowsRuntimeBufferExtensions]::AsBuffer($bytes)
            $bitmap = [Windows.Graphics.Imaging.SoftwareBitmap]::CreateCopyFromBuffer(
                $buffer, [Windows.Graphics.Imaging.BitmapPixelFormat]::Gray8,
                $width, $height, [Windows.Graphics.Imaging.BitmapAlphaMode]::Ignore)
            $result = Read-OcrBitmap $bitmap
            $lineId = 0
            $words = @(foreach ($line in $result.Lines) {
                foreach ($word in $line.Words) {
                    $r = $word.BoundingRect
                    ,@($lineId, $word.Text, $r.X, $r.Y, $r.Width, $r.Height)
                }
                $lineId++
            })
            $page = @{ i = $i; TextAngle = $result.TextAngle; words = $words }
            [Console]::WriteLine((ConvertTo-Json -InputObject $page -Depth 4 -Compress))
        }
    } finally {
        $reader.Dispose()
    }
    return
}

function Run-Ocr([string]$ImgPath) {
    if ([string]::IsNullOrEmpty($ImgPath) -or -not (Test-Path -LiteralPath $ImgPath)) {
        return @()
    }
    $file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($ImgPath)) ([Windows.Storage.StorageFile])
    $stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
    try {
        $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $result = Read-OcrBitmap $bitmap
        $lines = @(foreach ($line in $result.Lines) {
            $words = @(foreach ($w in $line.Words) {
                $r = $w.BoundingRect
                @{ text = $w.Text; x = [double]$r.X; y = [double]$r.Y; w = [double]$r.Width; h = [double]$r.Height }
            })
            @{ text = $line.Text; words = $words }
        })
        return ,$lines
    } finally {
        $stream.Dispose()
    }
}
$out = @{ h = Run-Ocr $HPath; v = Run-Ocr $VPath }
ConvertTo-Json -InputObject $out -Depth 6 -Compress
