"""
Hardware Actuation Controller (Stepper Motor TB6600 + Diaphragm Pump L298N)
AI Based Fabric Inspection System
"""

import time
import threading
from src.config import (
    STEPPER_PUL_PIN, STEPPER_DIR_PIN, STEPPER_ENA_PIN,
    PUMP_IN1_PIN, PUMP_IN2_PIN, PUMP_ENA_PIN,
    MOTOR_PULSE_DELAY, PRE_MARKING_DELAY, PUMP_MARKING_DURATION, POST_MARKING_PAUSE
)

# Detect and initialize GPIO backend (lgpio for Pi 5, RPi.GPIO for Pi 4/3, or Mock)
GPIO_MODE = "MOCK"
h_chip = None

try:
    import lgpio
    h_chip = lgpio.gpiochip_open(0)
    GPIO_MODE = "LGPIO"
    print("[GPIO] Utilizing lgpio interface (Raspberry Pi 5)")
except (ImportError, Exception):
    try:
        import RPi.GPIO as GPIO
        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)
        GPIO_MODE = "RPI_GPIO"
        print("[GPIO] Utilizing RPi.GPIO interface (Raspberry Pi 4/3)")
    except (ImportError, Exception):
        GPIO_MODE = "MOCK"
        print("[GPIO] Non-Raspberry Pi environment detected. Running in MOCK Mode.")

class GPIOController:
    """Manages physical actuation of NEMA 23 stepper motor & 12V liquid pump."""

    def __init__(self):
        self.gpio_mode = GPIO_MODE
        self.motor_running = False
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self._setup_pins()

    def _setup_pins(self):
        if self.gpio_mode == "LGPIO":
            for pin in [STEPPER_PUL_PIN, STEPPER_DIR_PIN, STEPPER_ENA_PIN, PUMP_IN1_PIN, PUMP_IN2_PIN, PUMP_ENA_PIN]:
                lgpio.gpio_claim_output(h_chip, pin)
            # Enable motor driver (Active LOW)
            lgpio.gpio_write(h_chip, STEPPER_ENA_PIN, 0)
            lgpio.gpio_write(h_chip, STEPPER_DIR_PIN, 1)
        elif self.gpio_mode == "RPI_GPIO":
            import RPi.GPIO as GPIO
            for pin in [STEPPER_PUL_PIN, STEPPER_DIR_PIN, STEPPER_ENA_PIN, PUMP_IN1_PIN, PUMP_IN2_PIN, PUMP_ENA_PIN]:
                GPIO.setup(pin, GPIO.OUT)
            GPIO.output(STEPPER_ENA_PIN, GPIO.LOW)
            GPIO.output(STEPPER_DIR_PIN, GPIO.HIGH)
            self.pump_pwm = GPIO.PWM(PUMP_ENA_PIN, 1000)
            self.pump_pwm.start(0)

    def step_motor_once(self):
        """Generates a single pulse for the stepper motor driver."""
        if self.gpio_mode == "LGPIO":
            lgpio.gpio_write(h_chip, STEPPER_PUL_PIN, 1)
            time.sleep(MOTOR_PULSE_DELAY)
            lgpio.gpio_write(h_chip, STEPPER_PUL_PIN, 0)
            time.sleep(MOTOR_PULSE_DELAY)
        elif self.gpio_mode == "RPI_GPIO":
            import RPi.GPIO as GPIO
            GPIO.output(STEPPER_PUL_PIN, GPIO.HIGH)
            time.sleep(MOTOR_PULSE_DELAY)
            GPIO.output(STEPPER_PUL_PIN, GPIO.LOW)
            time.sleep(MOTOR_PULSE_DELAY)
        else:
            # Mock pulse delay
            time.sleep(MOTOR_PULSE_DELAY * 2)

    def start_motor(self):
        """Starts continuous motor rotation."""
        self.motor_running = True

    def stop_motor(self):
        """Halts motor rotation instantly."""
        self.motor_running = False
        if self.gpio_mode == "LGPIO":
            lgpio.gpio_write(h_chip, STEPPER_ENA_PIN, 1) # Disable driver
        elif self.gpio_mode == "RPI_GPIO":
            import RPi.GPIO as GPIO
            GPIO.output(STEPPER_ENA_PIN, GPIO.HIGH)

    def resume_motor(self):
        """Re-enables motor driver."""
        if self.gpio_mode == "LGPIO":
            lgpio.gpio_write(h_chip, STEPPER_ENA_PIN, 0)
        elif self.gpio_mode == "RPI_GPIO":
            import RPi.GPIO as GPIO
            GPIO.output(STEPPER_ENA_PIN, GPIO.LOW)
        self.motor_running = True

    def trigger_marking_sequence(self, callback=None):
        """
        Executes synchronized defect marking sequence:
        1. Halt stepper motor
        2. Wait 500ms stabilization delay
        3. Activate diaphragm pump for specified duration (300ms)
        4. Turn off pump and resume motor
        """
        def _sequence():
            with self.lock:
                print("🛑 [ACTUATION] Defect confirmed. Halting fabric movement...")
                self.stop_motor()

                print(f"⏳ [ACTUATION] Stabilization delay ({PRE_MARKING_DELAY}s)...")
                time.sleep(PRE_MARKING_DELAY)

                print("💧 [ACTUATION] Actuating 12V diaphragm pump marking nozzle...")
                self._activate_pump(PUMP_MARKING_DURATION)

                print(f"⏸️ [ACTUATION] Post-marking delay ({POST_MARKING_PAUSE}s)...")
                time.sleep(POST_MARKING_PAUSE)

                print("▶️ [ACTUATION] Resuming fabric movement...")
                self.resume_motor()

                if callback:
                    callback()

        threading.Thread(target=_sequence, daemon=True).start()

    def _activate_pump(self, duration=0.3):
        """Drives diaphragm pump via L298N H-Bridge."""
        print(f"   [PUMP] ON ({duration}s)")
        if self.gpio_mode == "LGPIO":
            lgpio.gpio_write(h_chip, PUMP_IN1_PIN, 1)
            lgpio.gpio_write(h_chip, PUMP_IN2_PIN, 0)
            lgpio.tx_pwm(h_chip, PUMP_ENA_PIN, 1000, 100) # 100% duty cycle
            time.sleep(duration)
            lgpio.gpio_write(h_chip, PUMP_IN1_PIN, 0)
            lgpio.gpio_write(h_chip, PUMP_IN2_PIN, 0)
            lgpio.tx_pwm(h_chip, PUMP_ENA_PIN, 0, 0)
        elif self.gpio_mode == "RPI_GPIO":
            import RPi.GPIO as GPIO
            GPIO.output(PUMP_IN1_PIN, GPIO.HIGH)
            GPIO.output(PUMP_IN2_PIN, GPIO.LOW)
            self.pump_pwm.ChangeDutyCycle(100)
            time.sleep(duration)
            GPIO.output(PUMP_IN1_PIN, GPIO.LOW)
            GPIO.output(PUMP_IN2_PIN, GPIO.LOW)
            self.pump_pwm.ChangeDutyCycle(0)
        else:
            time.sleep(duration)
        print("   [PUMP] OFF")

    def cleanup(self):
        """Cleans up GPIO handles on shutdown."""
        self.stop_motor()
        if self.gpio_mode == "LGPIO" and h_chip is not None:
            lgpio.gpiochip_close(h_chip)
        elif self.gpio_mode == "RPI_GPIO":
            import RPi.GPIO as GPIO
            GPIO.cleanup()
        print("[GPIO] Cleanup complete.")
