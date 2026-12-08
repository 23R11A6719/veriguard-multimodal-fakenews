param(
    [Parameter(Mandatory=$true)]
    [string]$ImagePath
)

$OutputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

try {
    Add-Type -AssemblyName System.Runtime.WindowsRuntime
    $methods = [System.WindowsRuntimeSystemExtensions].GetMethods()
    $asTaskGeneric = $null
    foreach ($m in $methods) {
        if ($m.Name -eq 'AsTask' -and $m.GetParameters().Count -eq 1) {
            $p = $m.GetParameters()[0]
            if ($p.ParameterType.Name -eq 'IAsyncOperation`1') {
                $asTaskGeneric = $m
                break
            }
        }
    }

    if (-not $asTaskGeneric) {
        Write-Error "WindowsRuntime AsTask method not found"
        exit 1
    }

    function AwaitTask($WinRtTask, $ResultType) {
        $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
        $netTask = $asTask.Invoke($null, @($WinRtTask))
        $netTask.Wait(-1) | Out-Null
        return $netTask.Result
    }

    $resolved = (Resolve-Path $ImagePath).Path
    $storageFileType = [Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]
    $fileOp = [Windows.Storage.StorageFile]::GetFileFromPathAsync($resolved)
    $file = AwaitTask $fileOp $storageFileType

    $streamOp = $file.OpenAsync([Windows.Storage.FileAccessMode]::Read)
    $streamType = [Windows.Storage.Streams.IRandomAccessStream, Windows.Storage.Streams, ContentType = WindowsRuntime]
    $stream = AwaitTask $streamOp $streamType

    $decoderType = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType = WindowsRuntime]
    $decoderOp = [Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)
    $decoder = AwaitTask $decoderOp $decoderType

    $softwareBitmapType = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType = WindowsRuntime]
    $bitmapOp = $decoder.GetSoftwareBitmapAsync()
    $bitmap = AwaitTask $bitmapOp $softwareBitmapType

    $lang = [Windows.Globalization.Language, Windows.Globalization, ContentType = WindowsRuntime]::new("en-US")
    $ocrEngine = [Windows.Media.Ocr.OcrEngine, Windows.Media.Ocr, ContentType = WindowsRuntime]::TryCreateFromLanguage($lang)
    if (-not $ocrEngine) {
        $ocrEngine = [Windows.Media.Ocr.OcrEngine, Windows.Media.Ocr, ContentType = WindowsRuntime]::TryCreateFromUserProfileLanguages()
    }

    if (-not $ocrEngine) {
        Write-Error "OCR engine initialization failed"
        exit 1
    }

    $ocrResultType = [Windows.Media.Ocr.OcrResult, Windows.Media.Ocr, ContentType = WindowsRuntime]
    $ocrOp = $ocrEngine.RecognizeAsync($bitmap)
    $result = AwaitTask $ocrOp $ocrResultType

    if ($result -and $result.Text) {
        Write-Output $result.Text
    }
} catch {
    Write-Error $_.Exception.Message
}
