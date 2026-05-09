import streamlit as st
from transformers import pipeline
from PIL import Image

# تحميل مودل تصنيف الصور (هياخد وقت بسيط أول مرة يشتغل)
@st.cache_resource
def load_model():
    # بنستخدم بايبلاين جاهز لتصنيف الصور
    return pipeline("image-classification")

# واجهة التطبيق
st.title("Image Classification App 🖼️")
st.write("Upload any image, and the AI will tell you what it contains!")

# تحميل المودل في الخلفية
model = load_model()

# مكان لرفع الصورة بواسطة المستخدم
uploaded_file = st.file_uploader("Choose an image from your device...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # فتح الصورة وعرضها للمستخدم
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)
    
    # زرار الفحص
    if st.button("Analyze Image 🔍"):
        with st.spinner("Analyzing the image..."):
            # إرسال الصورة للمودل
            predictions = model(image)
            
            st.subheader("Results:")
            # عرض أفضل 3 توقعات
            for p in predictions[:3]:
                label = p['label']
                score = round(p['score'] * 100, 2)
                st.write(f"- **{label}**: {score}% confidence")