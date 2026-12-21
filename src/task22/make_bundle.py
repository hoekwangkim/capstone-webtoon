"""기존 입력의 사본과 실행 코드를 별도 폴더에 모읍니다. 원본은 변경하지 않습니다."""
import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

from evaluate import digest, read_rows
from output_protocol import LMFE_REVISION

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dev-inputs", type=Path, required=True)
    p.add_argument("--refresh-unrun", action="store_true", help="runs가 없는 준비 폴더만 갱신합니다.")
    args = p.parse_args()
    if args.refresh_unrun and (args.output / "runs").exists():
        raise ValueError("이미 실행 폴더가 있으므로 bundle을 갱신하지 않습니다.")
    rows = read_rows(args.inputs)
    counts = Counter(r["group"] for r in rows)
    if counts != {"error": 13, "nodiff": 39, "parting": 11}:
        raise ValueError(f"고정한 44교시 묶음과 다릅니다: {counts}")
    args.output.mkdir(parents=True, exist_ok=True)
    files = [(args.inputs, "inputs.jsonl")] + [(HERE / n, n) for n in ("judge_v4.txt", "run_baseline.py", "evaluate.py", "output_protocol.py", "answer_schema.json", "test_evaluate.py", "test_output_protocol.py")]
    for src, name in files:
        dest = args.output / name
        if dest.exists() and digest(src) != digest(dest) and not args.refresh_unrun:
            raise ValueError(f"기존 bundle이 달라 덮어쓰지 않습니다: {name}")
    for src, name in files:
        shutil.copyfile(src, args.output / name)
    smoke = read_rows(args.dev_inputs)
    if len(smoke) != 6 or any(r["group"] != "smoke" or r[s]["episode"] != "복학왕/ep003" for r in smoke for s in ("prev", "query")):
        raise ValueError("이전과 동일한 개발용 6개 입력만 사용합니다.")
    smoke_text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in smoke)
    smoke_path = args.output / "dev_smoke.jsonl"
    if smoke_path.exists() and smoke_path.read_text() != smoke_text:
        raise ValueError("기존 개발용 입력이 달라 덮어쓰지 않습니다.")
    smoke_path.write_text(smoke_text)
    cells = [('markdown',
      '# 44교시 baseline v4-json1 — H100\n'
      '\n'
      'JSON schema와 EOS 검사를 적용한 재측정입니다. 기존 v4 prompt와 63개 입력, model revision을 유지하고 H100 bf16으로 측정합니다.\n'
      '\n'
      '개발용 반복 검사 → 주요 52쌍 + 별도 가르마 11쌍 → 원시 결과 ZIP 다운로드 순서입니다. LoRA 학습은 실행하지 않습니다. test의 형식 실패를 보고 수정했으므로 독립 최종 '
      'test 성능으로 제시하지 않습니다.'),
     ('code',
      '%pip -q install transformers==5.22.2 accelerate==1.15.0 pillow==11.3.0 jsonschema==4.26.0 '
      "'lm-format-enforcer @ "
      "https://github.com/noamgat/lm-format-enforcer/archive/817f944fcc8851917c40300a47f62d1defc3ffc3.zip'\n"
      '!nvidia-smi --query-gpu=name,memory.total --format=csv'),
     ('code',
      'from google.colab import drive\n'
      'from pathlib import Path\n'
      'import unicodedata, json, shutil, subprocess, sys, hashlib\n'
      'from datetime import datetime, timezone\n'
      "drive.mount('/content/drive')\n"
      "root = Path('/content/drive/MyDrive')\n"
      'def child(parent, name):\n'
      "    return next(p for p in parent.iterdir() if unicodedata.normalize('NFC', p.name) == name)\n"
      "data = child(child(root, '캡디_웹툰 테스트'), 'webtoon_data')\n"
      "bundle = root / 'capstone_colab' / 'task22_baseline_v4_json1_h100'\n"
      "output = bundle / 'runs' / 't44_h100_bf16_v4_json1_01'\n"
      "smoke_output = bundle / 'runs' / 'dev_smoke_h100_v4_json1_01'\n"
      'assert bundle.is_dir() and data.is_dir()\n'
      'def freeze(target):\n'
      '    target.mkdir(parents=True, exist_ok=True)\n'
      "    for name in ('run_baseline.py', 'evaluate.py', 'output_protocol.py', 'answer_schema.json', "
      "'judge_v4.txt', 'inputs.jsonl', 'dev_smoke.jsonl'):\n"
      '        src, dest = bundle / name, target / name\n'
      '        if dest.exists():\n'
      '            assert dest.read_bytes() == src.read_bytes(), name\n'
      '        else:\n'
      '            shutil.copy2(src, dest)\n'
      "subprocess.run([sys.executable, '-m', 'unittest', '-v', 'test_evaluate', 'test_output_protocol'], "
      'cwd=bundle, check=True)\n'
      "print('고정 자료와 unit test 확인 완료')"),
     ('code',
      'freeze(smoke_output)\n'
      "subprocess.run([sys.executable, str(smoke_output / 'run_baseline.py'), '--data', str(data), '--inputs', "
      "str(smoke_output / 'dev_smoke.jsonl'), '--prompt', str(smoke_output / 'judge_v4.txt'), '--output', "
      "str(smoke_output), '--expected-gpu', 'H100', '--smoke'], check=True)\n"
      "print(json.loads((smoke_output / 'smoke.json').read_text()))"),
     ('code', None),
     ('code',
      'from IPython.display import Markdown, display\n'
      'from google.colab import files\n'
      'import zipfile\n'
      "score = json.loads((output / 'score.json').read_text())\n"
      "display(Markdown((output / 'report.md').read_text()))\n"
      "all_files = [p for p in (bundle / 'runs').rglob('*') if p.is_file() and '__pycache__' not in p.parts]\n"
      "manifest = {'created_at': datetime.now(timezone.utc).isoformat(), 'files': {str(p.relative_to(bundle)): "
      'hashlib.sha256(p.read_bytes()).hexdigest() for p in all_files}}\n'
      "zip_path = Path('/content/task22_baseline_v4_json1_h100_results.zip')\n"
      "with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:\n"
      '    for p in all_files:\n'
      '        z.write(p, str(p.relative_to(bundle)))\n'
      "    z.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2))\n"
      'files.download(str(zip_path))\n'
      "print('원시 결과 다운로드 요청 완료. 검증 후 런타임 연결 해제 및 삭제가 필요합니다.')")]
    cells[4] = ("code", (HERE / "baseline_cell.txt").read_text())
    cells[1] = ("code", cells[1][1].replace("\n!nvidia-smi", "\n%pip -q install --force-reinstall --no-deps 'lm-format-enforcer @ https://github.com/noamgat/lm-format-enforcer/archive/817f944fcc8851917c40300a47f62d1defc3ffc3.zip'\n!nvidia-smi"))
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "H100"},
          "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "cells": []}
    for i, (kind, text) in enumerate(cells):
        c = {"id": f"task22-{i}", "cell_type": kind, "metadata": {}, "source": text}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        nb["cells"].append(c)
    path = args.output / "baseline_v4_json1_h100.ipynb"
    if path.exists() and not args.refresh_unrun:
        if json.loads(path.read_text()) != nb:
            raise ValueError("다른 내용의 기존 notebook은 덮어쓰지 않습니다.")
    else:
        path.write_text(json.dumps(nb, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "counts": counts, "inputs_sha256": digest(args.inputs)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
