param(
    [string]$ZipPath = (Join-Path $PSScriptRoot 'resources\eWaste PCBs Classification.v1i.yolo26.zip'),
    [string]$AuditDir = (Join-Path $PSScriptRoot 'audit\overlap')
)
Add-Type -AssemblyName System.IO.Compression.FileSystem
Add-Type -AssemblyName System.Drawing
$ErrorActionPreference='Stop'
$csv=Import-Csv (Join-Path $AuditDir 'overlap_pairs.csv') | Where-Object {$_.iou_gt_0_5 -eq 'True'}
$zip=[IO.Compression.ZipFile]::OpenRead((Resolve-Path -LiteralPath $ZipPath).Path)
try {
    $entries=@($zip.Entries);$visualIndex=[Collections.Generic.List[object]]::new()
    foreach($group in ($csv | Group-Object image)) {
        $entry=$entries|Where-Object FullName -eq $group.Name|Select-Object -First 1
        if(-not $entry){throw "Image not found in ZIP: $($group.Name)"}
        $st=$entry.Open();$ms=[IO.MemoryStream]::new();$st.CopyTo($ms);$st.Dispose();$ms.Position=0
        $bmp=[Drawing.Bitmap]::new($ms);$g=[Drawing.Graphics]::FromImage($bmp);$thick=[math]::Max(2,[int]($bmp.Width/500))
        $blue=[Drawing.Pen]::new([Drawing.Color]::DeepSkyBlue,$thick);$orange=[Drawing.Pen]::new([Drawing.Color]::OrangeRed,$thick)
        $font=[Drawing.Font]::new('Arial',[math]::Max(9,[int]($bmp.Width/85)),[Drawing.FontStyle]::Bold);$blueBrush=[Drawing.SolidBrush]::new([Drawing.Color]::DeepSkyBlue);$orangeBrush=[Drawing.SolidBrush]::new([Drawing.Color]::OrangeRed)
        foreach($pair in $group.Group) {
            $x=[double]$pair.box_xmin*$bmp.Width;$y=[double]$pair.box_ymin*$bmp.Height;$w=([double]$pair.box_xmax-[double]$pair.box_xmin)*$bmp.Width;$h=([double]$pair.box_ymax-[double]$pair.box_ymin)*$bmp.Height
            $px=[double]$pair.poly_xmin*$bmp.Width;$py=[double]$pair.poly_ymin*$bmp.Height;$pw=([double]$pair.poly_xmax-[double]$pair.poly_xmin)*$bmp.Width;$ph=([double]$pair.poly_ymax-[double]$pair.poly_ymin)*$bmp.Height
            $g.DrawRectangle($blue,[float]$x,[float]$y,[float]$w,[float]$h);$g.DrawRectangle($orange,[float]$px,[float]$py,[float]$pw,[float]$ph)
            $g.DrawString("Box c$($pair.existing_class_id) L$($pair.existing_label_line)",$font,$blueBrush,[float]$x,[float][math]::Max(0,$y-18))
            $g.DrawString("Poly c$($pair.polygon_class_id) L$($pair.polygon_label_line) IoU $($pair.iou)",$font,$orangeBrush,[float]$px,[float][math]::Min($bmp.Height-20,$py+2))
        }
        $filename=([IO.Path]::GetFileNameWithoutExtension($entry.Name)+'.overlap.jpg');$bmp.Save((Join-Path (Join-Path $AuditDir 'suspicious_examples') $filename),[Drawing.Imaging.ImageFormat]::Jpeg)
        $visualIndex.Add([pscustomobject]@{split=$group.Group[0].split;image=$group.Name;visual="suspicious_examples/$filename";pairs_over_0_5=$group.Count;max_iou=($group.Group|Measure-Object {[double]$_.iou} -Maximum).Maximum})
        $blue.Dispose();$orange.Dispose();$font.Dispose();$blueBrush.Dispose();$orangeBrush.Dispose();$g.Dispose();$bmp.Dispose();$ms.Dispose()
    }
    $visualIndex|Export-Csv -NoTypeInformation -Encoding utf8 (Join-Path $AuditDir 'visual_index.csv')
    "Rendered $($visualIndex.Count) image(s) with IoU > 0.5."
} finally {$zip.Dispose()}
