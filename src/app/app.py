import os
import streamlit as st
import cv2
import numpy as np
from PIL import Image
import torch

# Page configuration
st.set_page_config(
    page_title="نظام كشف عيوب الطرق",
    page_icon="🛣️",
    layout="wide"
)

# Set RTL direction
st.markdown("""
    <style>
        .stApp {
            direction: rtl;
            text-align: right;
        }
    </style>
""", unsafe_allow_html=True)

# Title and description
st.title("🛣️ نظام كشف عيوب الطرق")
st.markdown("""
    نظام ذكي للكشف التلقائي عن عيوب الطرق مثل الشقوق والحفر والتقشر باستخدام الذكاء الاصطناعي.
    قم برفع صورة للطريق وسيقوم النظام بتحليلها واكتشاف العيوب إن وجدت.
""")

# Sidebar for navigation and settings
with st.sidebar:
    st.header("⚙️ الإعدادات")
    confidence_threshold = st.slider(
        "عتبة الثقة",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        help="تحديد الحد الأدنى لثقة الكشف"
    )
    
    st.markdown("---")
    st.markdown("### معلومات النظام")
    st.markdown(f"- إصدار PyTorch: {torch.__version__}")
    st.markdown(f"- دعم GPU: {'متاح ✅' if torch.cuda.is_available() else 'غير متاح ❌'}")
    
    if st.button("🔄 تحديث النموذج"):
        st.info("جاري تحديث النموذج...")
        # Add model update logic here

# Main content
uploaded_file = st.file_uploader(
    "📤 قم برفع صورة للطريق",
    type=["jpg", "jpeg", "png"]
)

col1, col2 = st.columns(2)

with col1:
    if uploaded_file is not None:
        # Display the uploaded image
        image = Image.open(uploaded_file)
        st.image(image, caption="الصورة المدخلة", use_column_width=True)
        
        # Convert to OpenCV format
        img_array = np.array(image)
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        # Add detection button
        if st.button("🔍 اكتشاف العيوب", use_container_width=True):
            with st.spinner("جاري تحليل الصورة..."):
                try:
                    # TODO: Add model inference code
                    # This is a placeholder for the actual model inference
                    # Replace with YOLOv5 model loading and prediction
                    st.session_state.detection_done = True
                    st.session_state.result_image = img_array
                    st.session_state.defects = [
                        {"type": "حفرة", "confidence": 0.85, "location": (100, 100, 200, 200)},
                        {"type": "شق", "confidence": 0.78, "location": (300, 300, 400, 400)}
                    ]
                    st.success("تم اكتشاف العيوب بنجاح!")
                except Exception as e:
                    st.error(f"حدث خطأ أثناء معالجة الصورة: {str(e)}")

with col2:
    if 'detection_done' in st.session_state and st.session_state.detection_done:
        # Display the result image with detections
        result_img = st.session_state.result_image.copy()
        
        # Draw bounding boxes
        for defect in st.session_state.defects:
            x1, y1, x2, y2 = defect['location']
            label = f"{defect['type']} {defect['confidence']:.2f}"
            
            # Draw rectangle
            color = (0, 0, 255)  # Red
            cv2.rectangle(result_img, (x1, y1), (x2, y2), color, 2)
            
            # Draw label background
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(result_img, (x1, y1 - 20), (x1 + w, y1), color, -1)
            
            # Draw label text
            cv2.putText(
                result_img, label, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
            )
        
        # Convert back to RGB for display
        result_img = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
        st.image(result_img, caption="نتيجة الكشف", use_column_width=True)
        
        # Show defect summary
        st.subheader("ملخص العيوب المكتشفة")
        for defect in st.session_state.defects:
            st.markdown(f"- **{defect['type']}**: ثقة {defect['confidence']*100:.1f}%")
            
            # Add repair suggestion based on defect type
            if defect['type'] == 'حفرة':
                st.markdown("  - *الاقتراح*: ترميم بالحشو الساخن")
            elif defect['type'] == 'شق':
                st.markdown("  - *الاقتراح*: ختم التشققات")
            elif defect['type'] == 'تقشر':
                st.markdown("  - *الاقتراح*: إعادة سفلتة")

# Add footer
st.markdown("---")
st.markdown("### كيفية الاستخدام")
st.markdown("""
1. قم برفع صورة للطريق
2. اضغط على زر "اكتشاف العيوب"
3. انتظر حتى يكتمل التحليل
4. شاهد العيوب المكتشفة والاقتراحات
""")

# Add model download function
def download_model():
    # TODO: Implement model download logic
    pass

# Run the app
if __name__ == "__main__":
    # Initialize session state
    if 'detection_done' not in st.session_state:
        st.session_state.detection_done = False
