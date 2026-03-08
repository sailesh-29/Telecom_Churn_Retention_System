import pandas as pd
import io

try:
    # Create a simple df
    df = pd.DataFrame({"A": [1, 2]})
    
    # Write it to buffer
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    
    # Read it back
    content = buf.getvalue()
    print("Reading back...", len(content), "bytes")
    
    df_read = pd.read_excel(io.BytesIO(content))
    print("Success:\n", df_read)
except Exception as e:
    import traceback
    traceback.print_exc()
