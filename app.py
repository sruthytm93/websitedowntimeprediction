import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

st.title("Website Downtime Prediction")

# Load data
df = pd.read_csv("website_downtime_dataset.csv")
df.fillna(df.mean(numeric_only=True), inplace=True)

# Preprocessing
df['timestamp'] = pd.to_datetime(df['timestamp'])
df['hour'] = df['timestamp'].dt.hour
df['weekday'] = df['timestamp'].dt.weekday
df.drop('timestamp', axis=1, inplace=True)

le = LabelEncoder()
df['server_id'] = le.fit_transform(df['server_id'])

x=df.drop('uptime_status', axis=1)
y=df['uptime_status']



model = RandomForestClassifier(n_estimators=100,random_state=42)
model.fit(x, y)

server_id = st.selectbox("Server", ["srv_1", "srv_2", "srv_3"])
cpu = st.number_input("CPU Usage (%)", 0, 100, 50)
latency = st.number_input("Network Latency (ms)", 10, 3000, 200)
errors_5xx = st.number_input("5xx Errors", 0, 100, 2)

# Fixed values (to keep UI simple)
memory = 60
disk_io = 20
requests = 500
errors_4xx = 5
response_time = 500
hour = 12
weekday = 2

# Encode server input
server_encoded = le.transform([server_id])[0]

# Create input row (ORDER MUST MATCH x.columns)
input_data = [[
    server_encoded,
    cpu,
    memory,
    disk_io,
    latency,
    requests,
    errors_4xx,
    errors_5xx,
    response_time,
    hour,
    weekday
]]

# ---------------------------------
# Prediction
# ---------------------------------
if st.button("Predict"):
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("Website Status: UP")
    else:
        st.error("Website Status: DOWN")