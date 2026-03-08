import streamlit as st
import pickle
import numpy as np
import pandas as pd
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
from PIL import Image


st.header('Emotion Based Music Recommendation')
st.subheader("📷 Uploaded Image")
select = st.selectbox('How do you want upload your image ',['Upload_image','camera'])
if select == 'Upload_image':
    filename = st.file_uploader("Upload an image",type=['png','jpg','jpeg','bmp'])
elif select == 'camera':
    filename = st.camera_input("Take a picture")
    
if filename is not None:
    if st.button('show upload picture'):
        st.image(filename)

model = tf.keras.models.load_model('ResNet50v2_Model.h5')

with open('Music_reco.pkl','rb') as file:
    Music_Player = pickle.load(file)

with open('Emotion_Classes.pkl','rb') as file:
    Emotion_Classes = pickle.load(file)
    
faceCascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)




def load_and_prep_image(filename, img_shape=224):

    file_bytes = np.asarray(bytearray(filename.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)

    GrayImg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = faceCascade.detectMultiScale(GrayImg, 1.1, 4)

    for x, y, w, h in faces:
        img = img[y:y+h, x:x+w]

    RGBImg = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    RGBImg = cv2.resize(RGBImg, (img_shape, img_shape))
    RGBImg = RGBImg / 255.0

    return RGBImg


# Predict emotion and recommend songs
def predict_emotion_and_recommend(filename):
    img = load_and_prep_image(filename)
    pred = model.predict(np.expand_dims(img, axis=0))
    pred_class = Emotion_Classes[np.argmax(pred)]
    recommendations = recommend_songs(pred_class)
    return pred_class, recommendations


# Recommend songs based on predicted emotion
def recommend_songs(pred_class):
    recommendations = []

    if pred_class == 'Disgust':
        recommendations = get_music_recommendations('Sad')
        
    elif pred_class in ['Happy', 'Sad']:
        recommendations = get_music_recommendations('Happy')
        
    elif pred_class in ['Fear', 'Angry']:
        recommendations = get_music_recommendations('Calm')
        
    elif pred_class in ['Surprise', 'Neutral']:
        recommendations = get_music_recommendations('Energetic')

    return recommendations

# Get music recommendations for a given mood
def get_music_recommendations(mood):
    songs = Music_Player[Music_Player['mood'] == mood]
    songs = songs.sort_values(by="popularity", ascending=False)[:5]
    recommendations = songs[['album', 'artist', 'name', 'popularity', 'release_date']].to_dict(orient='records')
    return recommendations

if filename is not None:
    if st.button('Music Recommend'):
        emotion , recommendations = predict_emotion_and_recommend(filename)
        st.success(f'Emotion is : {emotion}')
        df = pd.DataFrame(recommendations)
        st.dataframe(df)
else:
    st.warning("Please upload a image.")