/*
  ESP32 MICROPHONE  -  sends the voice to the laptop through the USB cable.
  You do not need to change anything in this file.

  WIRES (microphone INMP441 -> ESP32 board)
      VDD  ->  3V3     (never 5V / VIN: it can destroy the microphone)
      GND  ->  GND
      L/R  ->  GND
      SD   ->  GPIO 33 (printed on the board as D33 or 33)
      WS   ->  GPIO 25 (D25 or 25)
      SCK  ->  GPIO 26 (D26 or 26)

  Arduino IDE:  Tools > Board > esp32 > "ESP32 Dev Module"

  The small blue light on the board turns on when the laptop recognises
  a registered person.
*/
#include <ESP_I2S.h>

const int PIN_SD = 33;
const int PIN_WS = 25;
const int PIN_SCK = 26;
const int PIN_LIGHT = 2;

const int SAMPLE_RATE = 16000;       // sound measurements per second
const int BLOCK = 256;               // measurements in one packet (16 ms)
const int LOUDER = 8;                // the INMP441 is quiet, make it 8 times louder

I2SClass microphone;
int32_t raw[BLOCK];

// One packet: 'V' 'O' 'X' '1', packet number, checksum (2 bytes), sound (512 bytes)
struct __attribute__((packed)) Packet {
  char mark[4];
  uint8_t number;
  uint16_t checksum;
  int16_t sound[BLOCK];
} packet = {{'V', 'O', 'X', '1'}, 0, 0, {0}};

void setup() {
  pinMode(PIN_LIGHT, OUTPUT);
  Serial.setTxBufferSize(8192);
  Serial.begin(921600);
  microphone.setPins(PIN_SCK, PIN_WS, -1, PIN_SD);
  while (!microphone.begin(I2S_MODE_STD, SAMPLE_RATE, I2S_DATA_BIT_WIDTH_32BIT,
                           I2S_SLOT_MODE_MONO, I2S_STD_SLOT_LEFT)) {
    digitalWrite(PIN_LIGHT, !digitalRead(PIN_LIGHT));   // blinking = could not start
    delay(200);
  }
}

void loop() {
  static float average = 0;
  size_t wanted = sizeof(raw), have = 0;
  while (have < wanted) {
    have += microphone.readBytes((char *)raw + have, wanted - have);
  }

  uint16_t sum = 0;
  for (int i = 0; i < BLOCK; i++) {
    float value = raw[i] / 65536.0f;                    // 32-bit number -> 16-bit size
    average += 0.005f * (value - average);              // remove the constant part
    value = constrain((value - average) * LOUDER, -32767.0f, 32767.0f);
    packet.sound[i] = (int16_t)value;
    sum += (uint16_t)packet.sound[i];
  }
  packet.checksum = sum;
  Serial.write((const uint8_t *)&packet, sizeof(packet));
  packet.number++;

  while (Serial.available()) {                          // answer from the laptop
    char answer = Serial.read();
    if (answer == 'K') digitalWrite(PIN_LIGHT, HIGH);   // known person
    if (answer == 'U') digitalWrite(PIN_LIGHT, LOW);    // unknown or silence
  }
}
