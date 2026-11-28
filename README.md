# Insect detection with YOLOv12

## Streamlit

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-streamlit.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

เปิด http://localhost:8501 เพื่ออัปโหลดภาพ JPG/PNG/WEBP หรือลองภาพตัวอย่าง
ปรับ confidence, เลือกชนิดแมลง และดาวน์โหลดภาพผลตรวจจับกับตาราง CSV ได้
แอปเลือก `best.pt` ของรอบ train จริงล่าสุดโดยอัตโนมัติ พร้อมเลือก GPU/CPU
และเปลี่ยนโมเดลจากแถบด้านซ้ายได้ ภาพอัปโหลดใช้ประมวลผลในหน่วยความจำของแอป

## Notebook

เปิด `train_yolov12.ipynb` แล้วเลือก Python kernel ของ `.venv` ในโปรเจกต์นี้
รันตามลำดับจากบนลงล่าง ค่าเริ่มต้นคือ YOLOv12n, 100 epochs, image size 640, batch 8
weights จะดาวน์โหลดไว้ใน `models/` และผล train จะอยู่ใน `runs/detect/<ชื่อรอบ>/`

ใช้ [Ultralytics YOLO12](https://docs.ultralytics.com/models/yolo12/) บน Windows
ชื่อ pretrained weights คือ `yolo12n.pt` และไม่ต้องติดตั้ง FlashAttention
โปรเจกต์ต้นฉบับของผู้วิจัย: https://github.com/sunsmarterjie/yolov12

## ติดตั้งบนเครื่องใหม่

ใช้ Python 3.12 และ NVIDIA GPU พร้อม driver ที่รองรับ CUDA 12.8
รันใน PowerShell ภายในโฟลเดอร์โปรเจกต์:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements-yolov12.txt
```

ใน VS Code เลือก **Select Kernel > Python Environments > .venv\Scripts\python.exe**
ถ้าไม่เห็น environment ให้เลือก interpreter ด้วย path ของไฟล์นั้น
ตั้ง `SMOKE_TEST=True` เพื่อทดสอบ 1 epoch กับ train 2% ก่อนเริ่มรอบเต็ม
ถ้า memory ไม่พอ ลด `BATCH` เป็น 4 หรือ 2

ทดสอบรัน notebook ครบทุกเซลล์แล้วบน RTX 4060 Laptop GPU 8 GB ด้วย PyTorch
2.7.1+cu128 และ Ultralytics 8.4.214 โดย train 1 epoch กับ train 2% จากนั้น
ประเมิน validation และทำนาย 4 ภาพ ผลรอบทดสอบอยู่ใน `runs/smoke_test.ipynb`
และ `runs/detect/smoke_*` รอบนี้ใช้ตรวจ pipeline เท่านั้น ยังไม่ใช่โมเดลที่ train เต็ม

## Dataset

มี 6 คลาส: Chlumetia transversa, Deporaus marginatus Pascoe, Green-weevil,
Oriental-fruit-fly, Thrips และ rice_leaf_hopper

| Split | Images | ภาพไม่มี box |
| --- | ---: | ---: |
| train | 5,449 | 1,607 |
| valid | 756 | 550 |
| test | 410 | 304 |

ชุด valid และ test ไม่มี annotation ของ Chlumetia transversa,
Deporaus marginatus Pascoe และ rice_leaf_hopper จึงประเมินได้เฉพาะ 3 คลาสที่เหลือ
ควรเพิ่มตัวอย่างที่ติด label ของคลาสที่ขาด ก่อนใช้คะแนนยืนยันผลครบทั้ง 6 คลาส
ภาพที่มี label ว่างถูกเก็บเป็น background ตามข้อมูลเดิม

notebook สร้าง `data.local.yaml` ที่ระบุ dataset root ของเครื่องนั้น
เนื่องจาก path `../train/images` ใน `data.yaml` เดิมไม่ตรงกับโครงสร้างนี้
ทุกครั้งที่ย้าย dataset ให้รันเซลล์ตรวจ dataset เพื่อสร้าง path ใหม่

ใช้ `weights/best.pt` สำหรับทำนาย และ `weights/last.pt` สำหรับ resume รอบที่หยุดกลางทาง
ดู loss และ metrics ได้จาก `results.csv`, `results.png` และ `environment.json`
ในโฟลเดอร์ผล train แต่ละรอบ
