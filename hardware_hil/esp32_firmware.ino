#include <Arduino.h>

const int LED_PIN = 2;
const int LDR_PIN = 34;

void setup() {
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT);
  pinMode(LDR_PIN, INPUT);
}

void loop() {
  const int lightLevel = analogRead(LDR_PIN);
  Serial.print("{\"light_level\":");
  Serial.print(lightLevel);
  Serial.println("}");
  delay(1000);
}
