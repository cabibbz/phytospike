// Streams one analog channel as text, one sample per line, at a fixed rate.
// Read it with phytospike.realtime.SerialSource(port, baudrate=115200).
//
// Wiring: amplifier output -> A0, amplifier ground -> GND. The amplifier must keep its
// output inside the board's input range (0 to 5 V, or 0 to 3.3 V on 3.3 V boards).

const uint8_t INPUT_PIN = A0;
const unsigned long SAMPLE_RATE_HZ = 100;
const unsigned long PERIOD_US = 1000000UL / SAMPLE_RATE_HZ;
const uint8_t OVERSAMPLE = 8;  // readings averaged per sample, to reduce noise

unsigned long nextSample;

void setup() {
  Serial.begin(115200);
  nextSample = micros();
}

void loop() {
  // Signed difference, so the schedule survives the micros() rollover every 70 minutes.
  if ((long)(micros() - nextSample) >= 0) {
    nextSample += PERIOD_US;
    unsigned long sum = 0;
    for (uint8_t i = 0; i < OVERSAMPLE; i++) {
      sum += analogRead(INPUT_PIN);
    }
    Serial.println((float)sum / OVERSAMPLE, 2);
  }
}
