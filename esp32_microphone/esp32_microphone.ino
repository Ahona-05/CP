/*
  ESP32 MICROPHONE  -  sends the voice to the laptop through the USB cable.
  You do not need to change anything in this file.

  WIRES (microphone INMP441)       ESP32-S3      older ESP32
      VDD  ->                      3V3           3V3    (never 5V: it can destroy the microphone)
      GND  ->                      GND           GND
      L/R  ->                      GND           GND
      SCK  ->                      GPIO 4        GPIO 26
      WS   ->                      GPIO 5        GPIO 25
      SD   ->                      GPIO 6        GPIO 33

  Arduino IDE, menu Tools
      Board:            "ESP32S3 Dev Module"  (older ESP32: "ESP32 Dev Module")
      USB CDC On Boot:  Enabled when the cable is in the socket "USB",
                        Disabled when it is in the socket "COM" or "UART"

  The light on the board turns on when the laptop recognises a registered person.
*/
#include <ESP_I2S.h>

#if CONFIG_IDF_TARGET_ESP32S3
const int PIN_SCK = 4;
const int PIN_WS = 5;
const int PIN_SD = 6;
#else
const int PIN_SCK = 26;
const int PIN_WS = 25;
const int PIN_SD = 33;
#endif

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

void light(bool on) {
#ifdef RGB_BUILTIN
  rgbLedWrite(RGB_BUILTIN, 0, on ? 40 : 0, 0);          // green
#else
  pinMode(2, OUTPUT);
  digitalWrite(2, on);
#endif
}

void setup() {
  Serial.setTxBufferSize(8192);
  Serial.begin(921600);
  microphone.setPins(PIN_SCK, PIN_WS, -1, PIN_SD);
  while (!microphone.begin(I2S_MODE_STD, SAMPLE_RATE, I2S_DATA_BIT_WIDTH_32BIT,
                           I2S_SLOT_MODE_MONO, I2S_STD_SLOT_LEFT)) {
    light(true);                                        // blinking = could not start
    delay(200);
    light(false);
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
    if (answer == 'K') light(true);    // known person
    if (answer == 'U') light(false);   // unknown or silence
  }
}
