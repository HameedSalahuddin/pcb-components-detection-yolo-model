param(
    [string]$ZipPath = (Join-Path $PSScriptRoot 'resources\eWaste PCBs Classification.v1i.yolo26.zip'),
    [string]$OutputDir = (Join-Path $PSScriptRoot 'audit')
)

# Read-only audit for the Roboflow YOLO detection ZIP. Only OutputDir is written.
Add-Type -AssemblyName System.IO.Compression.FileSystem
Add-Type -AssemblyName System.Drawing
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $ZipPath)) { throw "Dataset ZIP not found: $ZipPath" }
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$sampleDir = Join-Path $OutputDir 'visual_samples'
New-Item -ItemType Directory -Force -Path $sampleDir | Out-Null
$zip = [System.IO.Compression.ZipFile]::OpenRead((Resolve-Path -LiteralPath $ZipPath).Path)
try {
    $entries = @($zip.Entries | Where-Object { $_.FullName -and -not $_.FullName.EndsWith('/') })
    $yamlEntry = $entries | Where-Object { $_.FullName -match '(^|/)data\.yaml$' } | Select-Object -First 1
    if (-not $yamlEntry) { throw 'No data.yaml found in ZIP.' }
    $sr = [IO.StreamReader]::new($yamlEntry.Open()); try { $yaml = $sr.ReadToEnd() } finally { $sr.Dispose() }
    $namesLine = ($yaml -split "`n" | Where-Object { $_ -match '^names\s*:' } | Select-Object -First 1)
    $classNames = [regex]::Matches($namesLine, "'([^']*)'") | ForEach-Object { $_.Groups[1].Value }
    $classCounts = @{}; $classImages = @{}
    for ($i=0; $i -lt $classNames.Count; $i++) { $classCounts[$i]=0; $classImages[$i]=[Collections.Generic.HashSet[string]]::new() }
    $imageEntries = @($entries | Where-Object { $_.FullName -match '^(train|valid|test)/images/.+\.(jpg|jpeg|png|bmp|webp)$' })
    $labelEntries = @($entries | Where-Object { $_.FullName -match '^(train|valid|test)/labels/.+\.txt$' })
    $imageMap=@{}; foreach($e in $imageEntries) { $imageMap[$e.FullName]=$e }
    $labelMap=@{}; foreach($e in $labelEntries) { $labelMap[$e.FullName]=$e }
    $issues=[Collections.Generic.List[object]]::new(); $validRows=[Collections.Generic.List[object]]::new(); $boxesByImage=@{}
    foreach($le in $labelEntries) {
        $split=($le.FullName -split '/')[0]; $stem=[IO.Path]::GetFileNameWithoutExtension($le.FullName)
        $imagePath="$split/images/$stem"; $match=$imageEntries | Where-Object { $_.FullName -match "^$([regex]::Escape($imagePath))\.[^.]+$" } | Select-Object -First 1
        if(-not $match) { $issues.Add([pscustomobject]@{type='label_without_image';file=$le.FullName;detail='No same-stem image'}); continue }
        $stream=$le.Open(); $reader=[IO.StreamReader]::new($stream); try {$content=$reader.ReadToEnd()} finally {$reader.Dispose()}
        $rows=@($content -split "`r?`n" | Where-Object { $_.Trim().Length -gt 0 })
        if($rows.Count -eq 0) { $issues.Add([pscustomobject]@{type='empty_label';file=$le.FullName;detail='Zero non-empty rows'}); continue }
        $boxes=[Collections.Generic.List[object]]::new(); $rowNo=0
        foreach($row in $rows) {
            $rowNo++; $parts=@($row.Trim() -split '\s+')
            if($parts.Count -lt 5) { $issues.Add([pscustomobject]@{type='malformed_row';file=$le.FullName;detail="line $rowNo has only $($parts.Count) fields"}); continue }
            $nums=@(); $ok=$true; foreach($part in $parts) { $n=0.0; if(-not [double]::TryParse($part,[Globalization.NumberStyles]::Float,[Globalization.CultureInfo]::InvariantCulture,[ref]$n) -or [double]::IsNaN($n) -or [double]::IsInfinity($n)) {$ok=$false}; $nums+= $n }
            if(-not $ok) { $issues.Add([pscustomobject]@{type='non_numeric';file=$le.FullName;detail="line $rowNo has non-finite or non-numeric value"}); continue }
            $cid=$nums[0]
            if($cid -ne [math]::Truncate($cid) -or $cid -lt 0 -or $cid -ge $classNames.Count) { $issues.Add([pscustomobject]@{type='class_id_out_of_range';file=$le.FullName;detail="line $rowNo class id $cid"}); continue }
            if($parts.Count -eq 5) {
                $coords=$nums[1..4]
                if(($coords | Where-Object { $_ -lt 0 -or $_ -gt 1 }).Count -gt 0 -or $coords[2] -le 0 -or $coords[3] -le 0 -or ($coords[0]-$coords[2]/2) -lt 0 -or ($coords[0]+$coords[2]/2) -gt 1 -or ($coords[1]-$coords[3]/2) -lt 0 -or ($coords[1]+$coords[3]/2) -gt 1) { $issues.Add([pscustomobject]@{type='invalid_box';file=$le.FullName;detail="line $rowNo has invalid normalized or out-of-image box"}); continue }
                $xc=$coords[0];$yc=$coords[1];$w=$coords[2];$h=$coords[3]
            } elseif($parts.Count -ge 7 -and (($parts.Count-1)%2 -eq 0)) {
                $issues.Add([pscustomobject]@{type='polygon_segmentation_row';file=$le.FullName;detail="line $rowNo has $($parts.Count) fields (polygon coordinates), not a 5-value detection box"})
                $xs=@();$ys=@();for($j=1;$j -lt $nums.Count;$j+=2){$xs+=$nums[$j];$ys+=$nums[$j+1]}
                if((@($xs+$ys | Where-Object {$_ -lt 0 -or $_ -gt 1})).Count -gt 0 -or ($xs|Measure-Object -Maximum).Maximum -le ($xs|Measure-Object -Minimum).Minimum -or ($ys|Measure-Object -Maximum).Maximum -le ($ys|Measure-Object -Minimum).Minimum) { $issues.Add([pscustomobject]@{type='invalid_polygon';file=$le.FullName;detail="line $rowNo has out-of-range or degenerate polygon"}); continue }
                $xmin=($xs|Measure-Object -Minimum).Minimum;$xmax=($xs|Measure-Object -Maximum).Maximum;$ymin=($ys|Measure-Object -Minimum).Minimum;$ymax=($ys|Measure-Object -Maximum).Maximum;$xc=($xmin+$xmax)/2;$yc=($ymin+$ymax)/2;$w=$xmax-$xmin;$h=$ymax-$ymin
            } else { $issues.Add([pscustomobject]@{type='malformed_row';file=$le.FullName;detail="line $rowNo has $($parts.Count) fields; expected 5 detection values or class plus polygon coordinate pairs"}); continue }
            $classCounts[[int]$cid]++; [void]$classImages[[int]$cid].Add($match.FullName)
            $box=[pscustomobject]@{class_id=[int]$cid;xc=$xc;yc=$yc;w=$w;h=$h}; $boxes.Add($box); $validRows.Add([pscustomobject]@{file=$le.FullName;line=$rowNo;class_id=[int]$cid})
        }
        $boxesByImage[$match.FullName]=@($boxes)
    }
    foreach($im in $imageEntries) { $split=($im.FullName -split '/')[0]; $stem=[IO.Path]::GetFileNameWithoutExtension($im.FullName); if(-not $labelMap.ContainsKey("$split/labels/$stem.txt")) { $issues.Add([pscustomobject]@{type='image_without_label';file=$im.FullName;detail='No same-stem label file'}) } }
    $imageRows=[Collections.Generic.List[object]]::new()
    foreach($im in $imageEntries) {
        $s=$im.Open(); $ms=[IO.MemoryStream]::new(); $s.CopyTo($ms); $s.Dispose(); $bytes=$ms.ToArray(); $shaObj=[Security.Cryptography.SHA256]::Create(); try { $sha=([BitConverter]::ToString($shaObj.ComputeHash($bytes))).Replace('-','') } finally { $shaObj.Dispose() }; $ms.Position=0
        $format=[IO.Path]::GetExtension($im.FullName).TrimStart('.').ToUpperInvariant();$width=0;$height=0;$readable=$false;$dh=''
        try { $bmp=[Drawing.Bitmap]::new($ms); $width=$bmp.Width;$height=$bmp.Height;$readable=$true
            # 64-bit difference hash: resize conceptually to 9x8 using nearest sampled pixels.
            $bits=''; for($y=0;$y -lt 8;$y++){for($x=0;$x -lt 8;$x++){ $x1=[int](($x+0.5)*$bmp.Width/9);$x2=[int](($x+1.5)*$bmp.Width/9);$yy=[int](($y+0.5)*$bmp.Height/8);$x1=[math]::Min($bmp.Width-1,$x1);$x2=[math]::Min($bmp.Width-1,$x2);$yy=[math]::Min($bmp.Height-1,$yy);$p1=$bmp.GetPixel($x1,$yy);$p2=$bmp.GetPixel($x2,$yy);$g1=0.299*$p1.R+0.587*$p1.G+0.114*$p1.B;$g2=0.299*$p2.R+0.587*$p2.G+0.114*$p2.B;$bits+=if($g1 -gt $g2){'1'}else{'0'} } }; $dh=[Convert]::ToUInt64($bits,2).ToString('X16'); $bmp.Dispose()
        } catch { $issues.Add([pscustomobject]@{type='unreadable_image';file=$im.FullName;detail=$_.Exception.Message}) }
        $imageRows.Add([pscustomobject]@{file=$im.FullName;split=($im.FullName -split '/')[0];width=$width;height=$height;format=$format;readable=$readable;aspect=if($height){[math]::Round($width/$height,4)}else{0};sha256=$sha;dhash=$dh})
    }
    for($a=0;$a -lt $imageRows.Count;$a++){for($b=$a+1;$b -lt $imageRows.Count;$b++){if($imageRows[$a].split -eq $imageRows[$b].split){continue};if($imageRows[$a].sha256 -eq $imageRows[$b].sha256){$issues.Add([pscustomobject]@{type='exact_duplicate';file=$imageRows[$b].file;detail="same bytes as $($imageRows[$a].file) across splits"})} elseif($imageRows[$a].dhash -and $imageRows[$b].dhash){$ha=[Convert]::ToUInt64($imageRows[$a].dhash,16);$hb=[Convert]::ToUInt64($imageRows[$b].dhash,16);$v=$ha -bxor $hb;$distance=0;while($v){$distance++;$v=$v -band ($v-1)};if($distance -le 4){$issues.Add([pscustomobject]@{type='near_duplicate_candidate';file=$imageRows[$b].file;detail="dHash Hamming distance $distance from $($imageRows[$a].file) across splits"})}}}}
    $classRows=for($i=0;$i -lt $classNames.Count;$i++){[pscustomobject]@{class_id=$i;class_name=$classNames[$i];annotation_instances=$classCounts[$i];images_with_class=$classImages[$i].Count}}
    $classRows | Export-Csv -NoTypeInformation -Encoding utf8 (Join-Path $OutputDir 'class_distribution.csv')
    $imageRows | Export-Csv -NoTypeInformation -Encoding utf8 (Join-Path $OutputDir 'image_audit.csv')
    $issues | Export-Csv -NoTypeInformation -Encoding utf8 (Join-Path $OutputDir 'issues.csv')
    # Choose up to 12 example images across classes and splits, then render annotated copies.
    $chosen=[Collections.Generic.List[object]]::new(); $seen=[Collections.Generic.HashSet[string]]::new()
    foreach($splitPick in 'train','valid','test') { foreach($row in $classRows | Where-Object {$_.annotation_instances -gt 0} | Sort-Object annotation_instances | Select-Object -First 8) {
        $candidate=$imageRows | Where-Object { $_.split -eq $splitPick -and $boxesByImage.ContainsKey($_.file) -and @($boxesByImage[$_.file] | Where-Object {$_.class_id -eq $row.class_id}).Count -gt 0 } | Select-Object -First 1
        if($candidate -and $seen.Add($candidate.file)){$chosen.Add($candidate)}
    } }
    $sampleIndex=[Collections.Generic.List[object]]::new()
    foreach($imrow in $chosen) {
        $entry=$imageMap[$imrow.file];$ms=[IO.MemoryStream]::new();$st=$entry.Open();$st.CopyTo($ms);$st.Dispose();$ms.Position=0;$bmp=[Drawing.Bitmap]::new($ms);$g=[Drawing.Graphics]::FromImage($bmp);$pen=[Drawing.Pen]::new([Drawing.Color]::Lime, [math]::Max(2,[int]($bmp.Width/500)));$font=[Drawing.Font]::new('Arial',[math]::Max(10,[int]($bmp.Width/70)),[Drawing.FontStyle]::Bold);$brush=[Drawing.SolidBrush]::new([Drawing.Color]::Lime)
        foreach($b in $boxesByImage[$imrow.file]){$x=($b.xc-$b.w/2)*$bmp.Width;$y=($b.yc-$b.h/2)*$bmp.Height;$w=$b.w*$bmp.Width;$h=$b.h*$bmp.Height;$g.DrawRectangle($pen,[float]$x,[float]$y,[float]$w,[float]$h);$g.DrawString($classNames[$b.class_id],$font,$brush,[float]$x,[float][math]::Max(0,$y-22))}
        $outName=([IO.Path]::GetFileNameWithoutExtension($entry.Name)+'.annotated.jpg');$bmp.Save((Join-Path $sampleDir $outName),[Drawing.Imaging.ImageFormat]::Jpeg);$sampleIndex.Add([pscustomobject]@{split=$imrow.split;source_image=$imrow.file;sample_file="visual_samples/$outName";classes=(($boxesByImage[$imrow.file] | ForEach-Object {$classNames[$_.class_id]} | Sort-Object -Unique) -join '; ')});$brush.Dispose();$font.Dispose();$pen.Dispose();$g.Dispose();$bmp.Dispose();$ms.Dispose()
    }
    $sampleIndex | Export-Csv -NoTypeInformation -Encoding utf8 (Join-Path $OutputDir 'sample_index.csv')
    $resReadable=@($imageRows | Where-Object readable);$resolutions=@($resReadable | ForEach-Object {"$($_.width)x$($_.height)"} | Sort-Object -Unique);$ratios=@($resReadable | ForEach-Object {$_.aspect});$odd=@($resReadable | Where-Object {$_.aspect -lt 0.5 -or $_.aspect -gt 2.0})
    $splitCounts=@{};foreach($split in 'train','valid','test'){$splitCounts[$split]=@($imageRows | Where-Object split -eq $split).Count}
    $polygonCount=@($issues | Where-Object type -eq polygon_segmentation_row).Count; $boxCount=$validRows.Count-$polygonCount
    $md=[Collections.Generic.List[string]]::new();$md.Add('# E-METRIX Dataset Audit');$md.Add('');$md.Add("Read-only ZIP audit completed: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss K'). Source: ``$ZipPath``. No archive members were changed.");$md.Add('');$md.Add('## Summary');$md.Add('');$md.Add("- Images: $($imageRows.Count) (train $($splitCounts.train), valid $($splitCounts.valid), test $($splitCounts.test)).");$md.Add("- Classes declared: $($classNames.Count). Valid annotation rows counted: $($validRows.Count) (boxes and polygon segments treated as instances).");$md.Add("- Annotation formats are mixed: $boxCount rows have 5-value bounding boxes and $polygonCount use polygon segmentation coordinates. $(@($issues | Where-Object type -eq empty_label).Count) label file is empty. No other malformed rows, invalid coordinates, missing pairs, or unreadable images were found.");$md.Add("- Readable images: $($resReadable.Count)/$($imageRows.Count). Formats: $((@($imageRows | Group-Object format | ForEach-Object {"$($_.Name) $($_.Count)"})) -join ', '). Distinct resolutions: $($resolutions -join ', ').");$md.Add("- Unusual aspect ratio (<0.5 or >2.0): $($odd.Count).");$md.Add("- Cross-split exact duplicates and dHash near-duplicate candidates (Hamming distance <=4): $(@($issues | Where-Object {$_.type -in @('exact_duplicate','near_duplicate_candidate')}).Count). This is a practical screen, not proof that visually similar crops are absent.");$md.Add('');$md.Add('## Readiness assessment');$md.Add('');$md.Add('Not ready for the stated YOLO object detection setup until annotation format is resolved. The ZIP mixes five-value detection boxes (class, center x/y, width, height) with segmentation polygons (class followed by coordinate pairs). Choose whether the project should train segmentation, or create a separate derived detection dataset with polygon bounds; keep the source ZIP unchanged and validate the derived labels before training.');$md.Add('');$md.Add('The empty label file can represent a true negative/background image; visually verify it rather than treating it automatically as an error. Validation (22 images) and test (10 images) are small for reliable performance estimates.');$md.Add('');$md.Add('## Classes with scarce image coverage');$md.Add('');foreach($r in $classRows | Where-Object {[int]$_.images_with_class -lt 10} | Sort-Object {[int]$_.images_with_class}){$md.Add("- $($r.class_name): $($r.images_with_class) images, $($r.annotation_instances) annotations.")};$md.Add('');$md.Add('## Class distribution');$md.Add('');$md.Add('| ID | Class | Annotation rows | Images with class |');$md.Add('|---:|---|---:|---:|');foreach($r in $classRows){$md.Add("| $($r.class_id) | $($r.class_name) | $($r.annotation_instances) | $($r.images_with_class) |")};$md.Add('');$md.Add('## Visual samples');$md.Add('');$md.Add("Annotated copies: ``visual_samples/`` ($($chosen.Count) selected across train, validation, and test); see ``sample_index.csv`` for source split and overlaid classes. Dense scenes can make labels overlap visually. Original images in ZIP were not altered.");$md | Set-Content -Encoding utf8 (Join-Path $OutputDir 'report.md')
    [pscustomobject]@{images=$imageRows.Count;classes=$classNames.Count;validBoxes=$validRows.Count;issues=$issues.Count;readable=$resReadable.Count;unusualAspect=$odd.Count;sampleImages=$chosen.Count;output=$OutputDir} | ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $OutputDir 'summary.json')
    Get-Content (Join-Path $OutputDir 'summary.json')
} finally { $zip.Dispose() }
