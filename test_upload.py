import requests
import pandas as pd
import numpy as np
import io

# Create a small dummy excel file in memory
df = pd.DataFrame({"A": [1, 2], "churn": [0, 1]})
excel_buffer = io.BytesIO()
df.to_excel(excel_buffer, index=False, engine="openpyxl")
excel_buffer.seek(0)

# Send it to the API
files = {'file': ('test.xlsx', excel_buffer, 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')}
try:
    response = requests.post("http://127.0.0.1:8000/upload", files=files)
    print("Status:", response.status_code)
    print("Response:", response.text)
except Exception as e:
    print("Error:", e)
