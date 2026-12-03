param(
    [ValidateRange(0, 1)]
    [double]$Probability = 0.82,
    [ValidateRange(1, 300)]
    [int]$Seconds = 30,
    [string]$ServerUrl = 'http://127.0.0.1:4174'
)

Write-Host 'SkySentry RF test bridge'
Write-Host 'This test uses the phone hotspot as a controlled Wi-Fi/RF source.'
Write-Host 'The RF probability is manually entered and is not a drone classifier result.'

$end = (Get-Date).AddSeconds($Seconds)
while ((Get-Date) -lt $end) {
    $output = netsh wlan show interfaces | Out-String

    $channelMatch = [regex]::Match($output, '(?mi)^\s*Channel\s*:\s*(\d+)')
    $rssiMatch = [regex]::Match($output, '(?mi)^\s*Rssi\s*:\s*(-?\d+)')
    $ssidMatch = [regex]::Match($output, '(?mi)^\s*SSID\s*:\s*(.+?)\s*$')

    if (-not $channelMatch.Success -or -not $rssiMatch.Success) {
        Write-Host 'No connected Wi-Fi channel detected. Connect the laptop to the Android hotspot.' -ForegroundColor Yellow
    } else {
        $channel = [int]$channelMatch.Groups[1].Value
        $rssi = [int]$rssiMatch.Groups[1].Value
        $frequency = $channel -ge 36
            ? 5000 + ($channel * 5)
            : ($channel -ge 1 -and $channel -le 13)
                ? 2412 + (($channel - 1) * 5)
                : $null

        if ($null -ne $frequency) {
            $payload = @{ 
                frequency_mhz = $frequency
                rssi_dbm = $rssi
                rf_probability = $Probability
                channel = $channel
                source = "TEST Android hotspot; $($ssidMatch.Groups[1].Value)"
            } | ConvertTo-Json

            try {
                $response = Invoke-RestMethod `
                    -Uri "$ServerUrl/api/rf/sample" `
                    -Method Post `
                    -ContentType 'application/json' `
                    -Body $payload

                Write-Host ("{0}: Android/AP {1}, channel {2}, {3} MHz, RSSI {4} dBm, TEST probability {5:P0}" -f 
                    (Get-Date -Format 'HH:mm:ss'),
                    $ssidMatch.Groups[1].Value,
                    $channel,
                    $frequency,
                    $rssi,
                    $Probability)
            } catch {
                Write-Host "RF bridge POST failed: $($_.Exception.Message)" -ForegroundColor Red
            }
        }
    }

    Start-Sleep -Seconds 1
}
