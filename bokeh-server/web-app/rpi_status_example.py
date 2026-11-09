import serial # make sure pyserial, not serial is installed
import time

print("Example for displaying NN status info supplied by Pico on Contol Board")
ser = serial.Serial('/dev/serial0', baudrate=100000, timeout=0.1)
for i in range(5):
    time.sleep(0.05)
    ser.reset_input_buffer()

try:
    # Main loop
    while True:
        if ser.in_waiting > 10: # large part of a line already waiting
            linedata = ser.readline()
            if linedata[0] == 48: # == '0' -- message id, we might create others later
                intdata = [int(hval) for hval in linedata.decode().split(',')]
                voltage = (10+47)/10 * 3.3/4095 * intdata[1]
                current = 3.3/4095 * 1000 * intdata[2]
                temperature = 437.227 - 0.46825*intdata[3]
                fan_speed1 = intdata[4] * 30
                #fan_speed2 = intdata[5] * 30

                print(f" {voltage:5.2f} V  {current:4.0f} mA  {temperature:5.1f} ˚C  {fan_speed1:4d} RPM")#  {fan_speed2:4d} RPM")

        time.sleep(0.01) # we can do other things during this time

except KeyboardInterrupt: # Close the program by pressing Ctrl-C
    print("\nClosing")
    ser.close()
