
import streamlit as st
import requests

st.title("Imagewoof")

uploaded_image = st.file_uploader(
    "Choose photo",
    type=["png", "jpg", "jpeg"]
)

if uploaded_image is not None:
    st.image(uploaded_image, caption="Uploaded image")

    if st.button("Define sport"):
        files = {
            "file": (
                uploaded_image.name,
                uploaded_image.getvalue(),
                uploaded_image.type
            )
        }

        try:
            response = requests.post(
                "http://127.0.0.1:8000/predict",
                files=files,
                timeout=10
            )

            if response.status_code != 200:
                st.error(f"API error: {response.status_code}")
                st.write(response.text)
            else:
                result = response.json()
                class_id = result.get("class_id")
                class_name = result.get("class_name")

                if class_id is None or class_name is None:
                    st.error("Invalid prediction")
                else:
                    st.success(f"Prediction: {class_name} ({class_id})")

        except requests.exceptions.RequestException as e:
            st.error(f"Request failed: {e}")
