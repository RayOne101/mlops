import os
import time
import ngrok

listener = ngrok.forward(
    4200,
    authtoken=os.environ.get("NGROK_AUTHTOKEN"),
)
print(f"Tunnel open at: {listener.url()}")

try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    print("Closing tunnel...")
    ngrok.disconnect(listener.url())
