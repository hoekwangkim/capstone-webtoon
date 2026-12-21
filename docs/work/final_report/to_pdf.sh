#!/bin/zsh
# 보고서 docx를 Microsoft Word로 PDF로 바꿔 쪽수를 확인합니다(미리보기용).
# - Word는 샌드박스 때문에 자기 컨테이너 폴더에만 묻지 않고 저장합니다. 그곳에 사본을 두고 변환한 뒤 옮깁니다.
# - AppleScript의 close 명령이 이 환경에서 듣지 않아(-1708), 매번 이름이 다른 사본을 엽니다.
#   변환이 끝난 미리보기 창은 Word에 남으므로 저장하지 말고 닫습니다.
# - active document는 새로 연 사본이 아닐 수 있어(앞서 연 문서가 남음) 이름으로 지정합니다.
set -e
IN="$1"; OUT="$2"
C=~/Library/Containers/com.microsoft.Word/Data/Documents
TAG=$(date +%H%M%S)
cp "$IN" "$C/_pv_$TAG.docx"
# AppleScript open은 샌드박스 안 파일을 조용히 열지 않는 경우가 있어 LaunchServices로 엽니다.
open -a "Microsoft Word" "$C/_pv_$TAG.docx"
for i in {1..30}; do
  osascript -e 'tell application "Microsoft Word" to get name of every document' 2>/dev/null | grep -q "_pv_$TAG" && break
  sleep 1
done
osascript <<EOF
with timeout of 180 seconds
tell application "Microsoft Word"
  save as document "_pv_$TAG.docx" file name "$C/_pv_$TAG.pdf" file format format PDF
end tell
end timeout
EOF
mv "$C/_pv_$TAG.pdf" "$OUT"
/opt/anaconda3/bin/python -c "import pypdf,sys;print('pages',len(pypdf.PdfReader(sys.argv[1]).pages))" "$OUT"
