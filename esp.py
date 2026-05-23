import serial

ser = serial.Serial("COM8", 115200, timeout=2)

print("Listening for boot messages...\n")

while True:
    line = ser.readline().decode(errors="ignore").strip()
    if line:
        print(line)