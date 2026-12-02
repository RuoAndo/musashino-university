$files = Get-ChildItem -Path . -Filter "*.ipynb" -File

# 既存の番号を削除
$files = $files | ForEach-Object {
    [PSCustomObject]@{
        OldName = $_.Name
        BaseName = $_.Name -replace '^\d+[-_.\s]*', ''
        TempName = [guid]::NewGuid().ToString() + ".tmp"
        NewName = ""
    }
} | Sort-Object BaseName

# 新しい番号を割り当て
$i = 1

foreach ($file in $files) {
    $file.NewName = "{0:D2}-{1}" -f $i, $file.BaseName
    $i++
}

# 変更予定の一覧表示
$files | Format-Table OldName, NewName -AutoSize

# 実行確認
$answer = Read-Host "ファイル名を変更しますか？ (Y/n)"

if ($answer -match '^[Yy]$') {

    # 一時ファイル名に変更
    foreach ($file in $files) {
        Rename-Item -LiteralPath $file.OldName `
                    -NewName $file.TempName `
                    -ErrorAction Stop
    }

    # 新しい連番付きファイル名に変更
    foreach ($file in $files) {
        Rename-Item -LiteralPath $file.TempName `
                    -NewName $file.NewName `
                    -ErrorAction Stop
    }

    Write-Host "変更完了" -ForegroundColor Green

} else {
    Write-Host "キャンセルしました"
}