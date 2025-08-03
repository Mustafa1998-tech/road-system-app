import os
import torch
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union, Any
import cv2
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('road_defect_detector.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class ModelLoadError(Exception):
    """Custom exception for model loading errors"""
    pass

class PredictionError(Exception):
    """Custom exception for prediction errors"""
    pass

class RoadDefectDetector:
    """فئة للكشف عن عيوب الطرق باستخدام YOLOv5"""
    
    def __init__(self, model_path: Union[str, Path] = None):
        """
        تهيئة كاشف عيوب الطرق
        
        المعلمات:
            model_path: مسار النموذج المدرب (اختياري، إذا لم يتم توفيره سيتم تحميل النموذج المدمج)
        """
        self.model = None
        self.classes = ['حفرة', 'شق', 'تقشر']  # الفئات الافتراضية
        self.device = self._get_device()
        
        if model_path:
            self.load_model(model_path)
    
    def _get_device(self) -> str:
        """Get the available device (GPU/CPU)"""
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            logger.info(f"Found {gpu_count} GPU(s) available.")
            for i in range(gpu_count):
                logger.info(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            return 'cuda'
        logger.warning("CUDA is not available. Using CPU.")
        return 'cpu'
    
    def load_model(self, model_path: Union[str, Path]):
        """
        تحميل النموذج من المسار المحدد
        
        المعلمات:
            model_path: مسار ملف النموذج (.pt)
            
        يرفض:
            ModelLoadError: إذا فشل تحميل النموذج
        """
        try:
            model_path = Path(model_path)
            if not model_path.exists():
                error_msg = f"Model file not found: {model_path}"
                logger.error(error_msg)
                raise FileNotFoundError(error_msg)
                
            logger.info(f"Loading model from {model_path}...")
            start_time = datetime.now()
            
            # تحميل النموذج باستخدام PyTorch Hub
            self.model = torch.hub.load(
                'ultralytics/yolov5', 
                'custom', 
                path=str(model_path), 
                force_reload=True
            )
            
            # نقل النموذج إلى الجهاز المحدد
            self.model.to(self.device)
            
            # تعطيل التدرج التلقائي للاستدلال
            self.model.eval()
            
            load_time = (datetime.now() - start_time).total_seconds()
            logger.info(f"Model loaded successfully in {load_time:.2f} seconds")
            logger.info(f"Model device: {self.device.upper()}")
            
            # Verify model is loaded correctly
            if self.model is None:
                raise ModelLoadError("Failed to load model: Model is None")
                
            return True
            
        except Exception as e:
            error_msg = f"Error loading model: {str(e)}"
            logger.error(error_msg, exc_info=True)
            raise ModelLoadError(error_msg) from e
    
    def predict(self, 
               image: Union[np.ndarray, str, Path], 
               confidence_threshold: float = 0.5) -> Dict[str, Any]:
        """
        تنبؤ بالعيوب في صورة الطريق
        
        المعلمات:
            image: صورة إدخال (مسار ملف أو مصفوفة numpy)
            confidence_threshold: عتبة الثقة للكشف (0.0 إلى 1.0)
            
        العائد:
            قاموس يحتوي على النتائج:
            {
                'success': bool,
                'detections': List[Dict],  # قائمة بالعيوب المكتشفة
                'image': np.ndarray,      # صورة الإدخال
                'count': int,             # عدد العيوب المكتشفة
                'error': str              # رسالة خطأ في حالة الفشل
            }
            
        يرفض:
            PredictionError: إذا فشل التنبؤ
        """
        if self.model is None:
            error_msg = "Model not loaded. Call load_model() first."
            logger.error(error_msg)
            raise PredictionError(error_msg)
        
        try:
            # تحميل الصورة إذا كان الإدخال مسار ملف
            if isinstance(image, (str, Path)):
                image_path = Path(image)
                if not image_path.exists():
                    error_msg = f"Image file not found: {image_path}"
                    logger.error(error_msg)
                    return {
                        'success': False,
                        'error': error_msg,
                        'detections': [],
                        'count': 0,
                        'image': None
                    }
                
                logger.debug(f"Loading image from {image_path}")
                image = cv2.imread(str(image_path))
                if image is None:
                    error_msg = f"Failed to load image: {image_path}"
                    logger.error(error_msg)
                    return {
                        'success': False,
                        'error': error_msg,
                        'detections': [],
                        'count': 0,
                        'image': None
                    }
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # التحقق من صحة صورة الإدخال
            if not isinstance(image, np.ndarray) or image.size == 0:
                error_msg = "Invalid input image"
                logger.error(error_msg)
                return {
                    'success': False,
                    'error': error_msg,
                    'detections': [],
                    'count': 0,
                    'image': image if isinstance(image, np.ndarray) else None
                }
            
            logger.info(f"Running prediction on image (shape: {image.shape})")
            start_time = datetime.now()
            
            # إجراء الاستدلال
            with torch.no_grad():
                results = self.model(image)
            
            # معالجة النتائج
            detections = []
            
            try:
                # الحصول على النتائج كـ pandas DataFrame
                df = results.pandas().xyxy[0]
                
                # تصفية النتائج بناءً على عتبة الثقة
                df = df[df['confidence'] >= confidence_threshold]
                
                # تحويل النتائج إلى قائمة من القواميس
                for _, row in df.iterrows():
                    try:
                        class_id = int(row['class'])
                        class_name = (self.classes[class_id] 
                                    if class_id < len(self.classes) 
                                    else f'class_{class_id}')
                        
                        detection = {
                            'type': class_name,
                            'class_id': class_id,
                            'confidence': float(row['confidence']),
                            'location': (
                                int(row['xmin']),  # x1
                                int(row['ymin']),  # y1
                                int(row['xmax']),  # x2
                                int(row['ymax'])   # y2
                            )
                        }
                        detections.append(detection)
                        
                    except Exception as e:
                        logger.warning(f"Error processing detection: {str(e)}", exc_info=True)
                        continue
                
                inference_time = (datetime.now() - start_time).total_seconds()
                logger.info(f"Prediction completed in {inference_time:.3f} seconds")
                logger.info(f"Detected {len(detections)} objects")
                
                # إرجاع النتائج
                return {
                    'success': True,
                    'detections': detections,
                    'image': image,
                    'count': len(detections),
                    'inference_time': inference_time
                }
                
            except Exception as e:
                error_msg = f"Error processing results: {str(e)}"
                logger.error(error_msg, exc_info=True)
                raise PredictionError(error_msg) from e
            
        except Exception as e:
            error_msg = f"Prediction failed: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return {
                'success': False,
                'error': error_msg,
                'detections': [],
                'count': 0,
                'image': image if 'image' in locals() and isinstance(image, np.ndarray) else None
            }
    
    @staticmethod
    def draw_detections(image: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """
        رسم الصناديق المحيطة والتسميات على الصورة
        
        المعلمات:
            image: صورة الإدخال (RGB)
            detections: قائمة بالكشف عن الكائنات
            
        العائد:
            صورة مع الصناديق المرسومة (RGB)
            
        يرفض:
            ValueError: إذا كانت صورة الإدخال غير صالحة
        """
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            error_msg = "Invalid input image"
            logger.error(error_msg)
            raise ValueError(error_msg)
            
        if not detections:
            logger.warning("No detections to draw")
            return image.copy()
            
        try:
            # إنشاء نسخة من الصورة
            img = image.copy()
            
            # ألوان مختلفة لكل فئة
            colors = {
                'حفرة': (255, 0, 0),     # أزرق
                'شق': (0, 0, 255),       # أحمر
                'تقشر': (0, 165, 255)    # برتقالي
            }
            
            for det in detections:
                try:
                    x1, y1, x2, y2 = det['location']
                    label = f"{det['type']} {det['confidence']:.2f}"
                    color = colors.get(det['type'], (0, 255, 0))  # افتراضيًا أخضر
                    
                    # رسم المستطيل
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    
                    # حساب حجم النص
                    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                    
                    # رسم خلفية النص
                    cv2.rectangle(img, (x1, y1 - 20), (x1 + w, y1), color, -1)
                    
                    # إضافة النص
                    cv2.putText(
                        img, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
                    )
                    
                except Exception as e:
                    logger.warning(f"Error drawing detection: {str(e)}", exc_info=True)
                    continue
            
            return img
            
        except Exception as e:
            error_msg = f"Error drawing detections: {str(e)}"
            logger.error(error_msg, exc_info=True)
            raise ValueError(error_msg) from e
    
    def get_repair_suggestion(self, defect_type: str) -> str:
        """
        الحصول على اقتراح إصلاح لنوع العيب
        
        المعلمات:
            defect_type: نوع العيب (مثل 'حفرة', 'شق', 'تقشر')
            
        العائد:
            نص يحتوي على اقتراح الإصلاح
        """
        suggestions = {
            'حفرة': 'ترميم بالحشو الساخن',
            'شق': 'ختم التشققات',
            'تقشر': 'إعادة سفلتة'
        }
        suggestion = suggestions.get(defect_type, 'لا توجد توصية متاحة')
        logger.debug(f"Repair suggestion for {defect_type}: {suggestion}")
        return suggestion


def load_defect_detector(model_path: Union[str, Path] = None) -> Optional[RoadDefectDetector]:
    """
    تحميل كاشف عيوب الطرق
    
    المعلمات:
        model_path: مسار النموذج (اختياري)
        
    العائد:
        كائن RoadDefectDetector أو None في حالة الفشل
    """
    try:
        logger.info(f"Initializing RoadDefectDetector with model: {model_path}")
        detector = RoadDefectDetector(model_path)
        
        if model_path and not detector.model:
            logger.error(f"Failed to load model: {model_path}")
            return None
            
        logger.info("RoadDefectDetector initialized successfully")
        return detector
        
    except Exception as e:
        error_msg = f"Error initializing RoadDefectDetector: {str(e)}"
        logger.error(error_msg, exc_info=True)
        return None


# Example usage
if __name__ == "__main__":
    # Configure logging for the example
    logging.basicConfig(level=logging.DEBUG)
    
    try:
        # Example usage
        model_path = "path/to/your/model.pt"  # Update this path
        detector = load_defect_detector(model_path)
        
        if detector:
            # Test with a sample image
            image_path = "path/to/your/test_image.jpg"  # Update this path
            results = detector.predict(image_path)
            
            if results['success']:
                print(f"Detected {results['count']} defects")
                
                # Draw detections
                image_with_boxes = detector.draw_detections(
                    results['image'], 
                    results['detections']
                )
                
                # Save the result
                output_path = "detection_result.jpg"
                cv2.imwrite(output_path, cv2.cvtColor(image_with_boxes, cv2.COLOR_RGB2BGR))
                print(f"Result saved to {output_path}")
                
    except Exception as e:
        logger.error(f"Example failed: {str(e)}", exc_info=True)
