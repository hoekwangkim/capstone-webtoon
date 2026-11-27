from pathlib import Path
import sys, subprocess, shutil
b=Path('/content/drive/MyDrive/capstone_colab/task22_lora_sft_v1')
l=Path('/content/task22_lora_sft_v1_20261127')
r=b/'runs/diagnosis_bias_v1_01'
assert not r.exists(), '기존 진단을 덮어쓰지 않습니다.'
shutil.copy2(b/'diagnose_lora_bias.py',l/'diagnose_lora_bias.py')
with (b/'diagnosis_bias_v1_01.log').open('w',buffering=1) as log:
    proc=subprocess.Popen([sys.executable,'-u',str(l/'diagnose_lora_bias.py'),'--dataset',str(l/'sft_v1'),'--source-run',str(b/'runs/sft_v1_a100_lora_r8_01'),'--output',str(r)],cwd=l,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    for line in proc.stdout:
        print(line,end='',flush=True)
        log.write(line)
    result=proc.wait()
assert result==0, '진단 오류: Drive log를 확인합니다.'
print('진단 완료:',r)
