from pathlib import Path
import sys,subprocess,shutil
b=Path('/content/drive/MyDrive/capstone_colab/task22_lora_sft_v1')
l=Path('/content/task22_lora_sft_v1_20261127')
r=b/'runs/diagnosis_bias_v1_01/field_loss_matched_precision'
assert not r.exists()
shutil.copy2(b/'diagnose_lora_field_loss.py',l/'diagnose_lora_field_loss.py')
subprocess.run([sys.executable,'-u',str(l/'diagnose_lora_field_loss.py'),'--dataset',str(l/'sft_v1'),'--source-run',str(b/'runs/sft_v1_a100_lora_r8_01'),'--output',str(r)],cwd=l,check=True)
print('Field loss 검증 완료:',r)
