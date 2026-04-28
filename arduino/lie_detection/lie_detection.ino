#include <WiFi.h>
#include <HTTPClient.h>

const char* ssid = "LAPTOP-ACVN52S2 6000";
const char* password = "chiitti1234";

const char* serverURL = "http://172.23.143.209:5000/data";

#define ECG_PIN 34
#define LO_PLUS 26
#define LO_MINUS 27

#define WINDOW_SIZE 1400

int ecgBuffer[WINDOW_SIZE];

void setup() {

  Serial.begin(115200);
  delay(1000);

  Serial.println("ESP32 ECG STARTED");

  pinMode(LO_PLUS, INPUT);
  pinMode(LO_MINUS, INPUT);

  WiFi.begin(ssid, password);

  Serial.print("Connecting to WiFi");

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println("\nWiFi Connected!");
  Serial.print("ESP32 IP: ");
  Serial.println(WiFi.localIP());
}


void loop() {

  // Check electrode connection
  if (digitalRead(LO_PLUS) == 1 || digitalRead(LO_MINUS) == 1) {
    Serial.println("ECG Leads OFF - Check electrodes!");
    delay(500);
    return;
  }

  // Collect ECG samples
  for (int i = 0; i < WINDOW_SIZE; i++) {

    int ecgValue = analogRead(ECG_PIN);

    ecgBuffer[i] = ecgValue;

    // Print some values for debugging
    if (i % 200 == 0) {
      Serial.print("ECG sample: ");
      Serial.println(ecgValue);
    }

    delayMicroseconds(1500);   // ~666Hz sampling
  }


  if (WiFi.status() == WL_CONNECTED) {

    HTTPClient http;

    http.begin(serverURL);
    http.addHeader("Content-Type", "application/json");

    String payload = "{\"ecg\":[";

    for (int i = 0; i < WINDOW_SIZE; i++) {

      payload += String(ecgBuffer[i]);

      if (i < WINDOW_SIZE - 1)
        payload += ",";
    }

    payload += "]}";

    int httpResponseCode = http.POST(payload);

    Serial.print("Server response: ");
    Serial.println(httpResponseCode);

    http.end();
  }
  else {
    Serial.println("WiFi disconnected!");
  }

  delay(500);   // small pause before next window
}