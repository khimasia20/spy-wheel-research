$ErrorActionPreference = 'Stop'
$terminal = Join-Path $PSScriptRoot 'data/theta-terminal'
$jar = Join-Path $terminal 'ThetaTerminalv3.jar'
$java = Get-ChildItem -LiteralPath (Join-Path $terminal 'java21') -Filter java.exe -Recurse |
    Select-Object -First 1 -ExpandProperty FullName

if (-not $java -or -not (Test-Path -LiteralPath $jar)) {
    throw 'Portable Java 21 or ThetaTerminalv3.jar is missing.'
}

$previousKey = $env:THETADATA_API_KEY
try {
    if (-not $previousKey) {
        $key = Read-Host 'ThetaData API key (input hidden)' -AsSecureString
        if ($key.Length -eq 0) { throw 'A ThetaData API key is required.' }
        $env:THETADATA_API_KEY = [System.Net.NetworkCredential]::new('', $key).Password
    }
    Push-Location -LiteralPath $terminal
    try {
        & $java -jar $jar
    } finally {
        Pop-Location
    }
} finally {
    $env:THETADATA_API_KEY = $previousKey
}
