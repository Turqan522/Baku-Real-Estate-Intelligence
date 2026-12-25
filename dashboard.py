import json
import streamlit as st
from engine import MODEL, ROOT, features, predict
st.set_page_config(page_title='Baku | 2023', layout='wide')
results = json.loads((ROOT/'results.json').read_text())
st.title('Baku apartment listings · 2023')
st.caption('Historical asking prices in AZN. The sample excludes most locations and cannot estimate a current transaction price.')
left, right = st.columns(2)
with left:
    z = st.selectbox('Location',MODEL['zones'])
    a = st.slider('Area (m²)',35,200,95)
    r = st.slider('Rooms',1,5,3)
    h = st.slider('Building floors',1,30,16)
    f = st.slider('Floor',1,h, min(5,h)) if h > 1 else 1
    flags = [st.checkbox(k,True) for k in ['New building','Renovated','Title deed','Mortgage flag']]
    st.metric('Estimated listing price',f'{predict(features(z,a,r,f,h,*flags)):,.0f} AZN')
    st.write('Holdout error for this location', results['zones'][z])
with right:
    st.subheader('Holdout comparison')
    st.dataframe(results['metrics'])
    st.subheader('CatBoost · mean absolute SHAP')
    st.caption('Log-price units across all holdout rows. Individual location indicators are separate.')
    st.bar_chart(dict(sorted(results['shap'].items(), key=lambda kv:-kv[1])[:7]))
