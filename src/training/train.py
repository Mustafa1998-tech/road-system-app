import os
import sys
import yaml
import torch
import shutil
import argparse
import subprocess
from pathlib import Path
from datetime import datetime
from roboflow import Roboflow

def parse_arguments():
    parser = argparse.ArgumentParser(description='تدريب نموذج YOLOv5 للكشف عن عيوب الطرق')
    parser.add_argument('--api-key', type=str, help='Roboflow API key')
    parser.add_argument('--workspace', type=str, default='road-defects', help='اسم مساحة العمل في Roboflow')
    parser.add_argument('--project', type=str, default='road-defects-dataset', help='اسم المشروع في Roboflow')
    parser.add_argument('--version', type=int, default=1, help='إصدار مجموعة البيانات')
    parser.add_argument('--epochs', type=int, default=100, help='عدد دورات التدريب')
    parser.add_argument('--batch-size', type=int, default=16, help='حجم الدفعة للتدريب')
    parser.add_argument('--img-size', type=int, default=640, help='حجم الصورة للتدريب')
    parser.add_argument('--weights', type=str, default='yolov5s.pt', 
                       help='الأوزان الأولية (yolov5s.pt, yolov5m.pt, yolov5l.pt, yolov5x.pt)')
    return parser.parse_args()

class RoadDefectTrainer:
    def __init__(self, args):
        self.args = args
        self.project_root = Path(__file__).parents[2]
        self.data_dir = self.project_root / 'data'
        self.model_dir = self.project_root / 'models'
        self.setup_directories()
        
    def setup_directories(self):
        """إنشاء المجلدات المطلوبة"""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(exist_ok=True)
        print(f"تم إنشاء المجلدات في: {self.project_root}")
    
    def setup_environment(self):
        """تجهيز البيئة بتنزيل YOLOv5"""
        if not (self.project_root / 'yolov5').exists():
            print("جاري تنزيل YOLOv5...")
            subprocess.run(["git", "clone", "https://github.com/ultralytics/yolov5"], 
                         cwd=str(self.project_root), check=True)
            
            print("تثبيت المتطلبات...")
            subprocess.run(["pip", "install", "-r", "yolov5/requirements.txt"], 
                         cwd=str(self.project_root), check=True)
    
    def download_dataset(self):
        """تنزيل مجموعة البيانات من Roboflow"""
        print("جاري تنزيل مجموعة البيانات من Roboflow...")
        rf = Roboflow(api_key=self.args.api_key)
        project = rf.workspace(self.args.workspace).project(self.args.project)
        dataset = project.version(self.args.version).download("yolov5")
        
        # تحديث ملف data.yaml لاستخدام المسارات المطلقة
        data_yaml = Path(dataset.location) / "data.yaml"
        with open(data_yaml, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        
        # تحديث المسارات لاستخدام المسارات المطلقة
        base_path = Path(dataset.location)
        data['train'] = str(base_path / 'train' / 'images')
        data['val'] = str(base_path / 'valid' / 'images')
        data['test'] = str(base_path / 'test' / 'images')
        
        # حفظ ملف data.yaml المحدث
        with open(data_yaml, 'w', encoding='utf-8') as f:
            yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
        
        print(f"تم تنزيل البيانات في: {dataset.location}")
        return data_yaml
    
    def train_model(self, data_yaml):
        """تدريب النموذج"""
        print("بدء تدريب النموذج...")
        
        # إنشاء اسم فريد للتدريب
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"road_defect_detection_{timestamp}"
        
        # أمر التدريب
        cmd = [
            "python", "yolov5/train.py",
            "--img", str(self.args.img_size),
            "--batch", str(self.args.batch_size),
            "--epochs", str(self.args.epochs),
            "--data", str(data_yaml),
            "--weights", self.args.weights,
            "--name", run_name,
            "--cache", "ram" if torch.cuda.is_available() else "disk",
            "--exist-ok",
            "--project", str(self.model_dir)
        ]
        
        if torch.cuda.is_available():
            cmd.extend(["--device", "0"])
        
        print(f"أمر التدريب: {' '.join(cmd)}")
        
        # بدء التدريب
        try:
            process = subprocess.Popen(cmd, cwd=str(self.project_root), 
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, 
                                     text=True, encoding='utf-8')
            
            # عرض النتائج أثناء التدريب
            for line in process.stdout:
                print(line, end='')
            
            process.wait()
            
            # نسخ أفضل نموذج
            best_pt = self.model_dir / run_name / 'weights' / 'best.pt'
            if best_pt.exists():
                shutil.copy(best_pt, self.model_dir / "best.pt")
                print(f"\nتم حفظ النموذج في: {self.model_dir / 'best.pt'}")
            
            return process.returncode
            
        except Exception as e:
            print(f"حدث خطأ أثناء التدريب: {str(e)}")
            return 1

def main():
    # تحليل وسائط سطر الأوامر
    args = parse_arguments()
    
    # التحقق من وجود مفتاح API
    if not args.api_key:
        print("خطأ: يجب توفير مفتاح Roboflow API")
        print("استخدم: python train.py --api-key <your_api_key>")
        sys.exit(1)
    
    try:
        # إنشاء مدرب النموذج
        trainer = RoadDefectTrainer(args)
        
        # تجهيز البيئة
        trainer.setup_environment()
        
        # تنزيل مجموعة البيانات
        data_yaml = trainer.download_dataset()
        
        # تدريب النموذج
        return_code = trainer.train_model(data_yaml)
        
        if return_code == 0:
            print("\nتم الانتهاء من التدريب بنجاح!")
            print(f"يمكنك العثور على النموذج المدرب في: {trainer.model_dir / 'best.pt'}")
        else:
            print("\nحدث خطأ أثناء التدريب.")
        
        sys.exit(return_code)
        
    except Exception as e:
        print(f"حدث خطأ غير متوقع: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
